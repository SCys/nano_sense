import gc
import json
import os
import threading
import time
from contextlib import contextmanager
from loguru import logger
import ultralytics
import funasr

from config import config

# 所有 ModelManager 实例注册表，供看门狗扫描
_MODEL_MANAGERS = []
_WATCHDOG_STARTED = False


def _clear_cuda_cache() -> None:
    """安全清理 CUDA 显存缓存（延迟导入 torch，避免模块顶层依赖与 NameError）"""
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ModelManager:
    """管理模型的懒加载、超时自动下线和重新加载。

    - get() / use()：首次访问时加载；已加载则刷新访问时间并返回。
    - use() 上下文管理器：自动维护活跃引用计数，防止看门狗在推理执行中强行卸载导致 CUDA 崩溃。
    - 空闲超时由后台看门狗线程主动卸载（仅在 active_count == 0 且空闲超时时卸载）。
    - 注意：加载过程持锁执行，避免并发重复加载撑爆显存。
    """

    def __init__(self, loader, timeout_seconds, name="model"):
        self.loader = loader
        self.timeout = timeout_seconds
        self.name = name
        self._instance = None
        self._last_access = None
        self._active_count = 0
        self._lock = threading.Lock()
        _MODEL_MANAGERS.append(self)

    @property
    def loaded(self) -> bool:
        with self._lock:
            return self._instance is not None

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._active_count

    def get(self):
        """获取模型实例并刷新访问时间"""
        with self._lock:
            if self._instance is None:
                logger.info(f"[{self.name}] Loading model (first access)...")
                try:
                    self._instance = self.loader()
                except Exception:
                    self._instance = None
                    gc.collect()
                    _clear_cuda_cache()
                    raise
            self._last_access = time.time()
            return self._instance

    @contextmanager
    def use(self):
        """上下文管理器：安全借用模型并累加活跃引用计数，阻止运行中被卸载"""
        with self._lock:
            if self._instance is None:
                logger.info(f"[{self.name}] Loading model (first access)...")
                try:
                    self._instance = self.loader()
                except Exception:
                    self._instance = None
                    gc.collect()
                    _clear_cuda_cache()
                    raise
            self._active_count += 1
            self._last_access = time.time()
            instance = self._instance

        try:
            yield instance
        finally:
            with self._lock:
                self._active_count = max(0, self._active_count - 1)
                self._last_access = time.time()

    def unload_if_idle(self) -> bool:
        """若空闲时间超过 timeout 且当前无活跃推理，则卸载模型。

        由看门狗线程周期性调用；返回是否执行了卸载。
        """
        with self._lock:
            if self._instance is None or self._last_access is None:
                return False
            if self._active_count > 0:
                logger.debug(f"[{self.name}] In active use (active_count={self._active_count}), skip unload")
                return False
            idle = time.time() - self._last_access
            if idle >= self.timeout:
                logger.info(
                    f"[{self.name}] Idle for {idle:.0f}s >= timeout {self.timeout}s, "
                    f"auto-unloading..."
                )
                self._unload_model()
                return True
            return False

    def unload_if_unused(self) -> bool:
        """若当前已加载且无活跃推理，则立即卸载模型（用于显存不足或降级前主动让出显存）。"""
        with self._lock:
            if self._instance is None:
                return False
            if self._active_count > 0:
                logger.debug(f"[{self.name}] In active use (active_count={self._active_count}), cannot evict")
                return False
            logger.info(f"[{self.name}] Actively unloading unused model to free memory...")
            self._unload_model()
            return True

    def _unload_model(self):
        """卸载模型并清理资源"""
        if self._instance is not None:
            model_type = type(self._instance).__name__
            logger.info(f"[{self.name}] Unloading {model_type} instance...")

            # 删除引用
            del self._instance
            self._instance = None

            # 强制垃圾回收
            gc.collect()

            # 清理 CUDA 缓存（如果可用）
            _clear_cuda_cache()
            logger.debug(f"[{self.name}] CUDA cache cleared")

        logger.info(f"[{self.name}] Model unloaded successfully")


def _is_sensevoice(path: str) -> bool:
    return "sensevoice" in (path or "").lower()

def _load_primary_asr_recognizer():
    """
    加载主 ASR 模型（默认为 SenseVoice-Small）。
    SenseVoice 原生输出带标点文本并支持声音事件与情感识别，不需要外置 ct-punc 标点模型。
    若配置为主模型为非 SenseVoice 模型，则正常挂载 punc_model。
    """
    asr_config = config.get_asr_config()
    model_path = asr_config["model_path"]
    device = asr_config.get("device", "cuda:1")
    kwargs = {
        "model": model_path,
        "device": device,
        "disable_update": True,
    }
    if asr_config.get("vad_model"):
        kwargs["vad_model"] = asr_config["vad_model"]
        kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
    if not _is_sensevoice(model_path) and asr_config.get("punc_model"):
        kwargs["punc_model"] = asr_config["punc_model"]

    logger.info(
        f"Loading primary ASR recognizer from {model_path} "
        f"(vad={kwargs.get('vad_model')}, punc={kwargs.get('punc_model')}, device={kwargs['device']})..."
    )
    try:
        return funasr.AutoModel(**kwargs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and asr_fallback_manager.unload_if_unused():
            logger.warning(
                f"GPU {device} OOM while loading primary ASR, unloaded fallback ASR and retrying..."
            )
            gc.collect()
            _clear_cuda_cache()
            return funasr.AutoModel(**kwargs)
        raise

def _load_fallback_asr_recognizer():
    """
    加载备用 ASR 模型（默认为 SeACo-Paraformer）。
    挂载 fsmn-vad 与 ct-punc，具备专属热词偏置支持。
    """
    asr_config = config.get_asr_config()
    model_path = asr_config.get("fallback_model_path")
    if not model_path:
        raise RuntimeError("ASR fallback model path is not configured")
    device = asr_config.get("device", "cuda:1")
    kwargs = {
        "model": model_path,
        "device": device,
        "disable_update": True,
    }
    if asr_config.get("vad_model"):
        kwargs["vad_model"] = asr_config["vad_model"]
        kwargs["vad_kwargs"] = {"max_single_segment_time": 30000}
    if asr_config.get("punc_model"):
        kwargs["punc_model"] = asr_config["punc_model"]

    logger.info(
        f"Loading fallback ASR recognizer from {model_path} "
        f"(vad={kwargs.get('vad_model')}, punc={kwargs.get('punc_model')}, device={kwargs['device']})..."
    )
    try:
        return funasr.AutoModel(**kwargs)
    except RuntimeError as e:
        if "out of memory" in str(e).lower() and asr_primary_manager.unload_if_unused():
            logger.warning(
                f"GPU {device} OOM while loading fallback ASR, unloaded primary ASR and retrying..."
            )
            gc.collect()
            _clear_cuda_cache()
            return funasr.AutoModel(**kwargs)
        raise

# 兼容保留
_load_funasr_recognizer = _load_primary_asr_recognizer


# Vision model loader
def _load_vision_model():
    ultralytics_config = config.get_ultralytics_config()
    model_path = ultralytics_config["model_path"]
    logger.info(f"Loading ultralytics YOLO model from {model_path}...")
    ultralytics.checks(verbose=False)
    return ultralytics.YOLO(model_path, verbose=True)


# TTS model loader (VoxCPM2)
def _load_tts_model():
    """加载 OpenBMB VoxCPM2 模型。

    支持 30 种语言、48kHz 高采样率、声音设计（文本描述）与声音克隆（参考音频）。
    若 GPU 显存暂时被宿主机其他大型进程占满（OOM），自动清理显存并降级至 CPU 运行。
    """
    tts_config = config.get_tts_config()
    model_path = tts_config["model_path"]
    device = tts_config.get("device", "cuda:0")
    logger.info(f"Loading VoxCPM2 model from {model_path} on {device}...")

    import torch
    from voxcpm import VoxCPM

    try:
        model = VoxCPM.from_pretrained(
            model_path,
            load_denoiser=False,
            optimize=False,
            device=device,
        )
        logger.info(f"VoxCPM2 loaded successfully on {device} (sample_rate={model.tts_model.sample_rate})")
        return model
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            logger.warning(
                f"GPU {device} out of memory when loading VoxCPM2 ({e}), "
                f"clearing CUDA cache and falling back to CPU..."
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = VoxCPM.from_pretrained(
                model_path,
                load_denoiser=False,
                optimize=False,
                device="cpu",
            )
            logger.info(f"VoxCPM2 loaded successfully on CPU (fallback mode, sample_rate={model.tts_model.sample_rate})")
            return model
        raise


# 创建 ModelManager 实例（带名称用于日志追踪）
asr_primary_manager = ModelManager(
    _load_primary_asr_recognizer,
    config.get_asr_config()["timeout_seconds"],
    name="ASR-Primary",
)
asr_fallback_manager = ModelManager(
    _load_fallback_asr_recognizer,
    config.get_asr_config().get("fallback_timeout_seconds", 300),
    name="ASR-Fallback",
)
# 兼容别名
asr_manager = asr_primary_manager
vision_manager = ModelManager(
    _load_vision_model,
    config.get_ultralytics_config()["timeout_seconds"],
    name="Vision",
)
tts_manager = ModelManager(
    _load_tts_model,
    config.get_tts_config()["timeout_seconds"],
    name="TTS",
)


# Rerank model loader (BAAI/bge-reranker-v2-m3)
def _load_rerank_model():
    """加载 BAAI/bge-reranker-v2-m3 文本重排模型。"""
    rerank_config = config.get_rerank_config()
    model_path = rerank_config["model_path"]
    device = rerank_config.get("device", "cuda:0")
    logger.info(f"Loading Rerank model from {model_path} on {device}...")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    dtype = torch.float16 if device.startswith("cuda") and torch.cuda.is_available() else torch.float32

    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_path, dtype=dtype)
        model.to(device)
        model.eval()
        logger.info(f"Rerank model loaded successfully on {device}")
        return tokenizer, model
    except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            logger.warning(f"GPU {device} out of memory when loading Rerank model ({e}), falling back to CPU...")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            model = AutoModelForSequenceClassification.from_pretrained(model_path, dtype=torch.float32)
            model.to("cpu")
            model.eval()
            logger.info("Rerank model loaded successfully on CPU (fallback mode)")
            return tokenizer, model
        raise


rerank_manager = ModelManager(
    _load_rerank_model,
    config.get_rerank_config()["timeout_seconds"],
    name="Rerank",
)


# 提供获取模型的函数与上下文管理器
def get_asr_recognizer():
    return asr_primary_manager.get()


def use_asr_recognizer():
    return asr_primary_manager.use()


def get_fallback_asr_recognizer():
    return asr_fallback_manager.get()


def use_fallback_asr_recognizer():
    return asr_fallback_manager.use()


def unload_primary_asr_if_unused() -> bool:
    return asr_primary_manager.unload_if_unused()


def is_primary_asr_sensevoice() -> bool:
    return _is_sensevoice(config.get_asr_config().get("model_path", ""))


def get_vision_model():
    return vision_manager.get()


def use_vision_model():
    return vision_manager.use()


def get_tts_model():
    return tts_manager.get()


def use_tts_model():
    return tts_manager.use()


def get_rerank_model():
    return rerank_manager.get()


def use_rerank_model():
    return rerank_manager.use()


def _start_unload_watchdog(interval_seconds: int = 60):
    """启动后台看门狗：周期性检查各模型空闲时长，超时则自动下线。

    - interval_seconds：扫描间隔，默认 60s（卸载精度受此间隔影响）
    - daemon 线程，进程退出时自动结束，不阻塞服务关闭
    """
    global _WATCHDOG_STARTED
    if _WATCHDOG_STARTED:
        return
    _WATCHDOG_STARTED = True

    def _loop():
        while True:
            time.sleep(interval_seconds)
            for manager in list(_MODEL_MANAGERS):
                try:
                    if manager.unload_if_idle():
                        logger.info(f"[{manager.name}] Model offline, will reload on next request")
                except Exception as e:
                    logger.warning(f"[{manager.name}] Unload watchdog error: {e}")

    watchdog = threading.Thread(target=_loop, name="model-unload-watchdog", daemon=True)
    watchdog.start()
    logger.info(
        f"Model unload watchdog started (interval={interval_seconds}s, "
        f"managers={[m.name for m in _MODEL_MANAGERS]})"
    )


_start_unload_watchdog(60)
