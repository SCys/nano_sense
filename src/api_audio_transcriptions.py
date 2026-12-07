import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import librosa
import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from loguru import logger
from pydantic import BaseModel, Field

from globals import (
    is_primary_asr_sensevoice,
    unload_primary_asr_if_unused,
    use_asr_recognizer,
    use_fallback_asr_recognizer,
)

router = APIRouter()

MAX_AUDIO_BYTES = 100 * 1024 * 1024  # 100MB
SENSEVOICE_TAG_PATTERN = re.compile(r"<\|([^|>]+?)\|>", re.DOTALL)


class TranscriptionRequest(BaseModel):
    """音频转录查询参数模型（兼容 Query 传参；同时接口也支持 OpenAI 标准 Form 传参）"""
    model: Optional[str] = Field(None, description="指定 ASR 模型: sensevoice (默认主模型), paraformer (备用热词模型)")
    response_format: Optional[str] = Field(None, description="响应格式: json, text, verbose_json")
    timestamp_granularities: Optional[str] = Field(None, description="时间戳粒度")
    hotwords: Optional[str] = Field(None, description="自定义热词列表（空格分隔），传入时优先使用具备热词偏置能力的 SeACo-Paraformer")
    language: Optional[str] = Field(None, description="语言代码: auto, zh, en, yue, ja, ko")


def get_request_id(request: Request) -> str:
    """从请求头获取或生成请求ID"""
    request_id = request.headers.get("X-Request-ID")
    if not request_id:
        request_id = str(uuid.uuid4())
    return request_id


def clean_sensevoice_text(raw_text: str) -> str:
    """去除 SenseVoice 特殊富文本标记标签，保留干净转录文本"""
    return SENSEVOICE_TAG_PATTERN.sub("", raw_text).strip()


def extract_sensevoice_meta(raw_text: str) -> Dict[str, Any]:
    """提取 SenseVoice 返回的语言、情绪和事件标签（对齐 FunASR postprocess_utils 标签集）"""
    tags = SENSEVOICE_TAG_PATTERN.findall(raw_text)
    meta: Dict[str, Any] = {}
    if tags:
        meta["raw_tags"] = tags
        known_langs = {"zh", "en", "yue", "ja", "ko", "nospeech", "auto"}
        known_emotions = {
            "NEUTRAL",
            "HAPPY",
            "SAD",
            "ANGRY",
            "SURPRISED",
            "DISGUSTED",
            "FEARFUL",
            "EMO_UNKNOWN",
            # 兼容历史简称
            "SURPRISE",
            "DISGUST",
            "FEAR",
        }
        known_events = {
            "Speech",
            "Laughter",
            "Applause",
            "BGM",
            "Music",
            "Cry",
            "Sneeze",
            "Breath",
            "Cough",
            "Sing",
            "Speech_Noise",
            "Event_UNK",
        }
        known_events_lower = {e.lower(): e for e in known_events}
        for t in tags:
            t_lower = t.lower()
            t_upper = t.upper()
            if t_lower in known_langs:
                meta["language"] = t_lower
            elif t_upper in known_emotions:
                meta["emotion"] = t_upper
            elif t_lower in known_events_lower:
                meta["audio_event"] = known_events_lower[t_lower]
    return meta


def _join_text_chunks(chunks: List[str]) -> str:
    """拼接多段转写文本：中文无缝拼接，英文/ASCII 分段间自动补空格"""
    if not chunks:
        return ""
    merged = chunks[0]
    for chunk in chunks[1:]:
        if not chunk:
            continue
        prev_clean = clean_sensevoice_text(merged)
        next_clean = clean_sensevoice_text(chunk)
        if (
            prev_clean
            and next_clean
            and prev_clean[-1].isascii()
            and (prev_clean[-1].isalnum() or prev_clean[-1] in ".!?,;:")
            and next_clean[0].isascii()
            and next_clean[0].isalnum()
        ):
            merged = f"{merged} {chunk}"
        else:
            merged = f"{merged}{chunk}"
    return merged.strip()


def _extract_raw_text_from_funasr_result(asr_result) -> str:
    """从 FunASR 返回结果（含多段 VAD 输出）中提取包含富文本标签的原始文本。"""
    if isinstance(asr_result, str):
        return asr_result.strip()
    if isinstance(asr_result, dict):
        return str(asr_result.get("text", "")).strip()
    if isinstance(asr_result, list):
        chunks: List[str] = []
        for item in asr_result:
            if isinstance(item, dict):
                chunk_text = item.get("text", "")
                if chunk_text:
                    chunks.append(str(chunk_text).strip())
            elif isinstance(item, str) and item.strip():
                chunks.append(item.strip())
        return _join_text_chunks([c for c in chunks if c])
    return str(asr_result).strip()


def extract_text_from_funasr_result(asr_result) -> str:
    """从 FunASR 返回结果中提取纯净文本。"""
    raw_str = _extract_raw_text_from_funasr_result(asr_result)
    return clean_sensevoice_text(raw_str)


def load_audio(filename: str) -> np.ndarray:
    audio, sr = librosa.load(filename, sr=16000, mono=True)
    if sr != 16000:
        raise RuntimeError(f"librosa failed to resample audio to 16kHz (got {sr}Hz)")
    return np.ascontiguousarray(audio, dtype=np.float32)


def human_readable_size(num_bytes: int) -> str:
    if num_bytes == 0:
        return "0 B"
    size_name = ("B", "KB", "MB", "GB", "TB")
    i = int(np.log(num_bytes) / np.log(1024))
    p = 1024**i
    s = round(num_bytes / p, 2)
    return f"{s} {size_name[i]}"


def _safe_audio_suffix(filename: Optional[str]) -> str:
    """保留安全的原始音频后缀名，便于 librosa/ffmpeg 格式探测"""
    suffix = Path(filename or "").suffix.lower()
    if suffix and len(suffix) <= 10 and suffix[1:].isalnum():
        return suffix
    return ".wav"


def _sync_asr_pipeline(
    recognizer,
    samples: np.ndarray,
    is_sensevoice: bool = True,
    language: str = "auto",
    hotwords: Optional[str] = None,
) -> Tuple[str, Dict[str, Any], float]:
    """在工作线程池中执行声学模型解码"""
    decode_start = time.perf_counter()
    gen_kwargs: Dict[str, Any] = {"input": samples}

    if is_sensevoice:
        gen_kwargs["language"] = language or "auto"
        gen_kwargs["use_itn"] = True
    else:
        if hotwords:
            gen_kwargs["hotword"] = hotwords

    asr_result = recognizer.generate(**gen_kwargs)
    decode_ms = (time.perf_counter() - decode_start) * 1000

    raw_text = _extract_raw_text_from_funasr_result(asr_result)
    text = clean_sensevoice_text(raw_text)
    meta = extract_sensevoice_meta(raw_text) if is_sensevoice else {}
    return text, meta, decode_ms


def _run_with_primary_asr(
    samples: np.ndarray,
    is_sensevoice: bool,
    language: str,
    hotwords: Optional[str],
) -> Tuple[str, Dict[str, Any], float]:
    """在工作线程池中借用主 ASR 模型并执行推理（避免冷加载阻塞 asyncio 事件循环）"""
    with use_asr_recognizer() as recognizer:
        return _sync_asr_pipeline(
            recognizer=recognizer,
            samples=samples,
            is_sensevoice=is_sensevoice,
            language=language,
            hotwords=hotwords,
        )


def _run_with_fallback_asr(
    samples: np.ndarray,
    language: str,
    hotwords: Optional[str],
) -> Tuple[str, Dict[str, Any], float]:
    """在工作线程池中借用备用 ASR 模型并执行推理（避免冷加载阻塞 asyncio 事件循环）"""
    with use_fallback_asr_recognizer() as recognizer:
        return _sync_asr_pipeline(
            recognizer=recognizer,
            samples=samples,
            is_sensevoice=False,
            language=language,
            hotwords=hotwords,
        )


@router.post("/transcriptions")
async def transcribe(
    request: Request,
    file: UploadFile | None = File(None),
    query_params: TranscriptionRequest = Depends(),
    form_model: Optional[str] = Form(None, alias="model"),
    form_response_format: Optional[str] = Form(None, alias="response_format"),
    form_timestamp_granularities: Optional[str] = Form(None, alias="timestamp_granularities"),
    form_timestamp_granularities_list: Optional[List[str]] = Form(None, alias="timestamp_granularities[]"),
    form_hotwords: Optional[str] = Form(None, alias="hotwords"),
    form_language: Optional[str] = Form(None, alias="language"),
):
    """
    音频转录接口（同时兼容 OpenAI 标准 multipart/form-data 表单参数与 URL Query 参数）

    - **model**: 指定 ASR 模型: sensevoice (默认主模型), paraformer (备用热词模型)
    - **response_format**: 响应格式 (json, text, verbose_json)
    - **timestamp_granularities**: 时间戳粒度（如 segment，亦兼容 OpenAI SDK 的 `timestamp_granularities[]`）
    - **hotwords**: 自定义热词（空格分隔），传入时优先使用具备热词偏置能力的 SeACo-Paraformer
    - **language**: 语言代码 (auto, zh, en, yue, ja, ko)
    """
    request_id = get_request_id(request)
    log = logger.bind(request_id=request_id)

    # 兼容无文件请求
    if file is None:
        return {"text": ""}

    # Form 表单字段优先（OpenAI 标准），未传时回退至 Query 参数，最后使用默认值
    response_format = (form_response_format or query_params.response_format or "json").strip().lower() or "json"
    timestamp_granularities = (
        (form_timestamp_granularities_list[0] if form_timestamp_granularities_list else None)
        or form_timestamp_granularities
        or query_params.timestamp_granularities
    )
    req_model = (form_model or query_params.model or "sensevoice").strip().lower()
    hotwords = (form_hotwords or query_params.hotwords or "").strip() or None
    language = (form_language or query_params.language or "auto").strip() or "auto"

    start_total = time.perf_counter()
    content = await file.read()
    file_size = len(content)

    if file_size == 0:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    if file_size > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Audio file exceeds maximum allowed size of {MAX_AUDIO_BYTES // 1048576}MB",
        )

    file_type = file.content_type or f"audio/{Path(file.filename or '').suffix.lower().lstrip('.') or 'unknown'}"
    size_human = human_readable_size(file_size)

    # 路由决策：显式指定 paraformer 或携带 hotwords 时，使用备用热词模型
    primary_is_sensevoice = is_primary_asr_sensevoice()
    primary_model_name = "SenseVoice-Small" if primary_is_sensevoice else "FunASR-Primary"
    prefer_fallback = bool(hotwords) or any(k in req_model for k in ("paraformer", "seaco"))
    model_name_used = "SeACo-Paraformer" if prefer_fallback else primary_model_name

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=_safe_audio_suffix(file.filename)) as tmp:
            tmp.write(content)
            tmp_path = tmp.name

        receive_ms = (time.perf_counter() - start_total) * 1000

        # 前置解码音频：损坏或不支持的音频直接返回 400，避免无意义加载 GPU 模型或误触发降级
        load_start = time.perf_counter()
        try:
            samples = await run_in_threadpool(load_audio, tmp_path)
        except Exception as audio_err:
            log.warning(f"Invalid or unreadable audio file: {audio_err}")
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "invalid_audio",
                    "message": "Failed to decode uploaded audio file",
                    "request_id": request_id,
                },
            )
        load_ms = (time.perf_counter() - load_start) * 1000
        duration = len(samples) / 16000

        text: str = ""
        meta: Dict[str, Any] = {}
        decode_ms: float = 0.0

        if prefer_fallback:
            # 直接使用备用模型 SeACo-Paraformer（冷加载与推理均在线程池执行）
            text, meta, decode_ms = await run_in_threadpool(
                _run_with_fallback_asr,
                samples=samples,
                language=language,
                hotwords=hotwords,
            )
        else:
            # 优先使用主模型，异常时释放主模型显存并自动 Fallback 至 SeACo-Paraformer
            try:
                text, meta, decode_ms = await run_in_threadpool(
                    _run_with_primary_asr,
                    samples=samples,
                    is_sensevoice=primary_is_sensevoice,
                    language=language,
                    hotwords=None if primary_is_sensevoice else hotwords,
                )
            except Exception as exc:
                log.warning(f"⚠️ Primary ASR ({primary_model_name}) failed: {exc}. Falling back to SeACo-Paraformer...")
                await run_in_threadpool(unload_primary_asr_if_unused)
                model_name_used = "SeACo-Paraformer (Fallback)"
                text, meta, decode_ms = await run_in_threadpool(
                    _run_with_fallback_asr,
                    samples=samples,
                    language=language,
                    hotwords=hotwords,
                )

        total_ms = (time.perf_counter() - start_total) * 1000
        rtf = decode_ms / 1000 / duration if duration > 0 else 0.0

        log.info(
            f"✅ [ASR:{model_name_used}] Transcribed {duration:.2f}s "
            f"| size={size_human} "
            f"| receive={receive_ms:.1f}ms "
            f"| load={load_ms:.1f}ms "
            f"| decode={decode_ms:.1f}ms "
            f"| total={total_ms:.1f}ms "
            f"| RTF={rtf:.3f} "
            f"| type={file_type} "
            f"| request_id={request_id}"
        )

        need_segments = (response_format == "verbose_json") or (timestamp_granularities is not None)

        if response_format == "text":
            return PlainTextResponse(content=text)

        result: Dict[str, Any] = {"text": text}
        if need_segments:
            result["segments"] = [{"id": 0, "start": 0.0, "end": round(duration, 4), "text": text}]
            if response_format == "verbose_json":
                result.update(
                    {
                        "model": model_name_used,
                        "duration_seconds": round(duration, 4),
                        "file_size_bytes": file_size,
                        "file_size_human": size_human,
                        "file_type": file_type,
                        "timings": {
                            "receive_ms": round(receive_ms, 2),
                            "load_audio_ms": round(load_ms, 2),
                            "decode_ms": round(decode_ms, 2),
                            "total_ms": round(total_ms, 2),
                            "rtf": round(rtf, 3),
                        },
                    }
                )
                if meta:
                    result["meta"] = meta

        return result

    except HTTPException:
        raise
    except Exception as e:
        log.exception(f"ASR failed: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "transcription_failed",
                "message": "ASR transcription failed, please check server logs",
                "request_id": request_id,
            },
        )
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError as e:
                log.warning(f"Failed to delete temp file {tmp_path}: {e}")
