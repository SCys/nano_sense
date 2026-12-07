# NanoSense

> **NanoSense**: 极轻量、双卡协同的高性能 AI 多模态中台服务，提供高精度语音识别（ASR）、高保真语音合成与声音克隆（TTS）、图像目标检测（Vision）与文档重排（Rerank）能力。

系统采用**双卡解耦架构**与**全生命周期显存自管理机制（空闲超时自动释放）**，单服务即可高效承载四大本地 AI 推理能力。

---

## 🌟 核心功能一览

| 业务板块 | API 端点 | 核心模型与能力 | 运行设备 | 典型应用场景 |
|---|---|---|---|---|
| 🎙️ **语音识别 (ASR)** | `POST /v1/audio/transcriptions` | **SenseVoice-Small** (主模型) + **SeACo-Paraformer** (备用/热词模型)<br>• 中/粤/英/日/韩多语言极速识别，原生带标点、情感与声音事件标注<br>• 主模型显存仅 ~450MB，推理速度提升 4~5 倍 (RTF 低至 0.007)<br>• 传 `hotwords` 或指定模型时自动路由至 SeACo-Paraformer 专属热词偏置引擎 | **GTX 1050 Ti** (`cuda:1`) | 会议纪要转写、字幕生成、智能客服情感分析、语音输入法 |
| 🔊 **语音合成 (TTS)** | `POST /v1/audio/speech`<br>`POST /v1/audio/synthesize` | **OpenBMB VoxCPM2** (20亿参数)<br>• **OpenAI 兼容接口**（11 种预设音色全映射）<br>• **自然语言音色设计**（任意文字描述音色）<br>• **情绪/语气叠加**（轻快、沉稳、激动等）<br>• 原生 **48kHz 录音室级高清音质** | **Tesla T10** (`cuda:0`) | 智能助理播报、有声书朗读、数字人配音 |
| 🧬 **声音克隆 (Cloning)** | `POST /v1/audio/clone`<br>*(或 `/v1/audio/speech` 传 Base64)* | **VoxCPM2 复合克隆引擎**<br>• **3~10 秒极速音色复刻**<br>• **克隆+情绪微调**（复刻音色同时叠加语气）<br>• **极清克隆**（配合原台词极致保真） | **Tesla T10** (`cuda:0`) | 专属声音定制、角色声音复刻、个性化配音 |
| 👁️ **目标检测 (Vision)** | `POST /v1/vision/detection` | **Ultralytics YOLO11s**<br>• 毫秒级快速图像检测<br>• 输出精确边界框 (Bounding Box) 与置信度 | **Tesla T10** (`cuda:0`) | 人体/人脸识别、安防监控、画面内容分析 |
| 🔀 **文档重排 (Rerank)** | `POST /v1/rerank` | **BAAI bge-reranker-v2-m3** (5.67亿参数，FP16)<br>• **Cohere/Jina 兼容接口**<br>• 支持 8192 tokens 超长上下文、100+ 语言跨语种精排<br>• 显存仅占 ~1.09GB，打分分辨率极高 (`0.98+`) | **GTX 1050 Ti** (`cuda:1`) | RAG 知识库精排、精准语义过滤、搜索相关性重排 |

---

## 🖥️ 硬件架构与双卡分配（实测数据）

服务根据算力与显存特征，将计算负载自动分配至双卡，避免单一 GPU 显存过载：

```
                    ┌─────────────────── FastAPI / Docker (端口 5015) ───────────────────┐
                    │                                                                       │
                    ▼                                                                       ▼
      【GTX 1050 Ti (4GB)】 (cuda:1)                                          【Tesla T10 (16GB)】 (cuda:0)
  ┌─────────────────────────────────────┐                                 ┌─────────────────────────────────────┐
  │  🎙️ ASR 双模引擎 (主备协同)        │                                 │  🔊 VoxCPM2 语音合成与声音克隆      │
  │  • 主模型: SenseVoice-Small (~450MB)│                                 │  • 20亿参数，48kHz 采样率           │
  │  • 备用: SeACo-Paraformer (~2.19GB) │                                 │  • 显存占用: ~5.2 GB (余量 10.8GB)  │
  │  ─────────────────────────────────  │                                 │  ─────────────────────────────────  │
  │  🔀 bge-reranker-v2-m3 重排 (~1.09G)│                                 │  👁️ YOLO11s 视觉检测 (占 ~25MB)    │
  │  • 日常总显存仅 ~1.54 GB            │                                 │                                     │
  │  • 4GB 卡保留高达 ~2.46 GB 安全裕量 │                                 │                                     │
  └─────────────────────────────────────┘                                 └─────────────────────────────────────┘
```

### ⚡ 空闲自动下线机制 (Auto Offload)
* **懒加载 (Lazy Load)**：服务冷启动时 **0 MB 显存占用**，各模型仅在收到第一笔对应请求时初始化载入。
* **空闲自动卸载**：后台守护线程每 60 秒巡检一次，空闲超时后执行 `gc.collect()` 与 `cuda.empty_cache()`，**将占用的显存彻底归还给系统（降至 0 MB）**，下次调用时自动秒级拉起。
  * **GTX 1050 Ti** (`cuda:1`)：
    * 主 ASR 模型 (`SenseVoice-Small`，仅 ~450MB)：空闲 **30 分钟** 卸载，保持日常热响应。
    * 备用 ASR 模型 (`SeACo-Paraformer`，~2.19GB) 与 Rerank (`bge-reranker-v2-m3`，~1.09GB)：空闲 **5 分钟** 即卸载，为 4GB 卡尽快腾出显存。
  * **Tesla T10** (`cuda:0`，TTS / Vision)：空闲 **30 分钟** 才卸载。

---

## 📦 模型下载列表与一键下载 (Model Downloads)

服务启动前需确保模型文件已放置在 `data/` 目录下。本项目提供了完整的官方直链对照表及一键自动下载脚本，支持 ModelScope（国内高速镜像）与 HuggingFace 源：

### 1. 官方模型下载直链对照表

| 业务分类 | 模型组件 | 官方模型 ID / 直链 | 存放目录 (相对于项目根目录) | 模型大小 | 说明 |
|---|---|---|---|---|---|
| 🎙️ **ASR 识别 (主模型)** | **SenseVoice-Small** | [ModelScope iic/SenseVoiceSmall](https://www.modelscope.cn/models/iic/SenseVoiceSmall) | `data/iic/SenseVoiceSmall` | ~893 MB | 50+ 语言多任务极速识别（显存仅 ~450MB，原生标点/情绪/事件输出） |
| 🎙️ **ASR 识别 (备用/热词)** | **SeACo-Paraformer Large** | [ModelScope iic/speech_seaco_paraformer_large...](https://www.modelscope.cn/models/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch) | `data/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch` | ~953 MB | 具备专属 SeACo 热词偏置，5万小时工业普通话/方言 |
| 🎙️ **ASR 切片** | **FSMN-VAD** (语音切分) | [ModelScope iic/speech_fsmn_vad_zh-cn-16k-common-pytorch](https://www.modelscope.cn/models/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch) | 自动缓存或 `data/iic/speech_fsmn_vad_zh-cn-16k-common-pytorch` | ~3.9 MB | 自动过滤静音，实现长音频智能分段 |
| 🎙️ **ASR 标点** | **CT-Transformer Punc** (标点断句) | [ModelScope iic/punc_ct-transformer_cn-en-common-vocab471067-large](https://www.modelscope.cn/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large) | 自动缓存或 `data/iic/punc_ct-transformer_cn-en-common-vocab471067-large` | ~1.2 GB | 备用 Paraformer 模型的中文标点恢复与断句排版 |
| 🔊 **TTS 合成/克隆** | **OpenBMB VoxCPM2** (2B) | **ModelScope**: [openbmb/VoxCPM2](https://www.modelscope.cn/models/openbmb/VoxCPM2)<br>**HuggingFace**: [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | `data/openbmb/VoxCPM2` | ~4.7 GB | 48kHz 录音室采样率、支持音色设计与参考音频克隆 |
| 🔀 **文档重排 (Rerank)** | **BAAI bge-reranker-v2-m3** | **ModelScope**: [BAAI/bge-reranker-v2-m3](https://www.modelscope.cn/models/BAAI/bge-reranker-v2-m3)<br>**HuggingFace**: [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | `data/BAAI/bge-reranker-v2-m3` | ~1.1 GB (FP16) | 100+ 语言多模态 Cross-Encoder 语义精排模型（支持 8K 长文本） |
| 👁️ **目标检测** | **Ultralytics YOLO11s** (默认) | [GitHub Releases v8.3.0/yolo11s.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) | `data/yolo11s.pt` | ~19 MB | COCO 80 类别检测 (47.0% mAP) |
| 👁️ **目标检测 (备选)** | **Ultralytics YOLO11n** (超轻量) | [GitHub Releases v8.3.0/yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt) | `data/yolo11n.pt` | ~5.4 MB | 极致轻量版 (39.5% mAP) |

### 2. 命令行快速下载方式

```bash
# 1. 下载 YOLO11s 目标检测权重
curl -L -o data/yolo11s.pt https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt

# 2. 通过 ModelScope 下载 ASR 主模型 (SenseVoice-Small) 与备用热词模型 (SeACo-Paraformer)
modelscope download --model iic/SenseVoiceSmall --local_dir data/iic/SenseVoiceSmall
modelscope download --model iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch --local_dir data/iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch

# 3. 通过 ModelScope / HuggingFace 下载 VoxCPM2 语音合成/克隆模型
modelscope download --model openbmb/VoxCPM2 --local_dir data/openbmb/VoxCPM2
# 或使用 HuggingFace:
# huggingface-cli download openbmb/VoxCPM2 --local-dir data/openbmb/VoxCPM2
```

### 3. 一键自动下载脚本

```bash
# 执行 Bash 脚本一键下载全部所需模型 (包含 ASR/TTS/Vision)
./scripts/download_models.sh

# 或者使用 Python 脚本按需指定下载项
python scripts/download_models.py --all           # 下载全部模型 (默认)
python scripts/download_models.py --tts           # 仅下载 VoxCPM2
python scripts/download_models.py --asr           # 仅下载 ASR 全栈模型
python scripts/download_models.py --vision        # 仅下载 YOLO11s
python scripts/download_models.py --source huggingface  # 指定从 HuggingFace 下载
```

---

## 🚀 快速启动

### 方式一：Docker Compose（推荐，开箱即用）

```bash
cd /data
docker compose up -d --build ai
# 服务已启动，监听宿主机 http://localhost:5015
```

### 方式二：本地虚拟环境运行

```bash
cd src
uv sync --extra torch
uvicorn main:app --host 0.0.0.0 --port 8000
```

配置位于 `main.toml`（支持环境变量覆盖：`ASR_DEVICE`、`TTS_DEVICE`、`ASR_MODEL_PATH`、`TTS_MODEL_PATH`、`CORS_ALLOW_ORIGINS` 等）。

---

## 📡 接口使用指南与完整 cURL 示例

### 1. 语音合成与自然语言音色设计 (`POST /v1/audio/speech`)

**OpenAI 兼容格式**，支持 11 种预设音色、自由自然语言描述音色及情绪微调：

```bash
# 示例：使用 OpenAI 预设音色 nova + 情绪控制
curl http://localhost:5015/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "voxcpm2",
    "input": "您好，欢迎使用复合语音合成服务！",
    "voice": "nova",
    "instructions": "稍微放慢语速，带有一点微笑感",
    "response_format": "mp3",
    "speed": 1.0
  }' --output speech.mp3
```

```bash
# 示例：直接用自然语言描述定制任意音色
curl http://localhost:5015/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "各位听众朋友大家好，欢迎收听今晚的夜间新闻。",
    "voice": "低沉富有磁性的中年男播音员声音",
    "instructions": "沉稳专业、富有讲述感",
    "response_format": "wav"
  }' --output news.wav
```

* **预设音色列表**：`alloy`、`echo`、`fable`、`onyx`、`nova`、`shimmer`、`ash`、`ballad`、`coral`、`sage`、`verse`
* **支持格式**：`mp3`、`wav`、`flac`、`ogg`、`opus`、`aac`、`pcm`（48kHz 采样率）

---

### 2. 声音克隆 (Voice Cloning)

**方式 A：直接上传 3~10 秒录音文件复刻声音（推荐）**

```bash
curl http://localhost:5015/v1/audio/clone \
  -F "file=@speaker.wav" \
  -F "text=这是一段通过参考音频直接克隆生成的语音，音色高度还原。" \
  -F "instructions=自信沉稳的语气" \
  -F "response_format=wav" \
  --output cloned.wav
```

**方式 B：通过 OpenAI 格式传 Base64 音频**

```bash
curl http://localhost:5015/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "这是一段基于 Base64 音频克隆生成的内容。",
    "reference_audio": "data:audio/wav;base64,UklGRi...",
    "instructions": "开心的语气",
    "response_format": "mp3"
  }' --output cloned.mp3
```

* **极清克隆 (Ultimate Cloning)**：传入 `prompt_text`（参考音频对应的原文本台词），保真度最高。

---

### 3. 语音识别 (ASR) (`POST /v1/audio/transcriptions`)

采用 **SenseVoice-Small (主模型) + SeACo-Paraformer (备用/热词模型)** 双模架构。默认使用 SenseVoice-Small 实现极速低显存识别与原生标点、情绪识别；传入 `hotwords` 或指定模型时自动路由至 SeACo-Paraformer 专属热词偏置引擎：

```bash
# 1. 默认主模型转录 (SenseVoice-Small，极速且自带标点)
curl http://localhost:5015/v1/audio/transcriptions \
  -F "file=@meeting.mp3"

# 2. 携带自定义专有热词 (自动路由至 SeACo-Paraformer 热词偏置引擎)
curl "http://localhost:5015/v1/audio/transcriptions?hotwords=达摩院%20通义千问" \
  -F "file=@tech_speech.wav"

# 3. 纯文本格式直接返回
curl "http://localhost:5015/v1/audio/transcriptions?response_format=text" \
  -F "file=@voice.wav"

# 4. 详细模式 (返回耗时、分段及 SenseVoice 语言/情绪/事件元数据)
curl "http://localhost:5015/v1/audio/transcriptions?response_format=verbose_json" \
  -F "file=@interview.ogg"
```

---

### 4. 图像目标检测 (`POST /v1/vision/detection`)

```bash
curl http://localhost:5015/v1/vision/detection \
  -F "image=@photo.jpg"

# 返回示例:
# {
#   "predictions": [
#     {"x_min": 120.5, "y_min": 85.0, "x_max": 310.2, "y_max": 450.0, "confidence": 0.94, "label": "person"}
#   ]
# }
```

---

### 5. 文档重排 (`POST /v1/rerank`)

支持标准 Cohere / Jina 协议，输入检索 Query 和多个候选 Documents，输出按语义相关度降序排列的精排列表：

```bash
curl http://localhost:5015/v1/rerank \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bge-reranker-v2-m3",
    "query": "NanoSense 的显存管理机制是什么？",
    "documents": [
      "NanoSense 采用 30 分钟无请求看门狗自动释放显存到 0 MB。",
      "YOLO11s 是当前默认的图像目标检测模型。",
      "VoxCPM2 是一个 48kHz 采样率的语音合成与克隆模型。"
    ],
    "top_n": 2,
    "return_documents": true
  }'
```

**返回示例**：
```json
{
  "id": "rerank-7f8a9b2c1234",
  "results": [
    {
      "index": 0,
      "relevance_score": 0.9800,
      "document": {
        "text": "NanoSense 采用 30 分钟无请求看门狗自动释放显存到 0 MB。"
      }
    },
    {
      "index": 1,
      "relevance_score": 0.0001,
      "document": {
        "text": "YOLO11s 是当前默认的图像目标检测模型。"
      }
    }
  ],
  "model": "bge-reranker-v2-m3",
  "usage": {
    "total_tokens": 86
  }
}
```

---

## 📊 模型选型与评测记录（重要：勿重复评估）

> 本节记录已完成的模型选型结论与实测对比。未来更换/新增模型前请先阅读，避免重新下载已被否决的候选。

### 1. TTS 选型 —— 选定 `OpenBMB VoxCPM2`（2026-08）

**候选与能力实测对比：**

| 候选模型 | 参考音频克隆 | 自然语言指定音色 | 情绪/语气复合控制 | 输出采样率 | 显存占用 | 结论 |
|---|---|---|---|---|---|---|
| ✅ **VoxCPM2** (`data/openbmb/`) | ✅ **完全支持**（3秒极速克隆） | ✅ **完全支持**（前置提示词） | ✅ **完全支持**（克隆+语气叠加） | **48kHz**（内置 AudioVAE） | ~5.2 GB (bfloat16) | **最优选，全面胜出** |
| ❌ Qwen3-TTS-VoiceDesign (`data/wavekat/`) | ❌ 不支持（无音频编码器） | ✅ 支持 | ❌ 不支持克隆叠加 | 24kHz | ~4 GB (ONNX) | 否决：无克隆能力，且 ONNX 存在 CUDA 版本依赖 |
| ❌ VibeVoice-1.5B (`data/microsoft/`) | ❌ 仅支持预设角色 | ❌ | ❌ | 24kHz | ~5.1 GB | 否决：专用于 90 分钟 4 人播客长对话，不适合常规 TTS |
| ❌ VoxCPM2-4bit (MLX) (`data/mlx-community/`) | — | — | — | — | — | 否决：为 Apple Silicon (Mac) 专有 MLX 格式，Linux 无法运行 |

**选定与清理记录（2026-08）：**
* **选定理由**：VoxCPM2 是唯一能够同时满足“自然语言音色设计” + “参考音频声音克隆” + “克隆叠加情绪控制” + “48kHz 超高音质”的全能型模型。
* **已清理的无用 TTS 模型（释放约 25.6 GB 磁盘空间）**：
  * 删除 `data/wavekat/`（Qwen3-TTS，18 GB）
  * 删除 `data/microsoft/`（VibeVoice-1.5B，5.1 GB）
  * 删除 `data/mlx-community/`（VoxCPM2-4bit MLX，2.5 GB）
  * 删除 `data/voxcpm2-4bit/`（空目录）

---

### 2. ASR 选型 —— 选定 `seaco_paraformer_large`（2026-08）

**候选与实测对比（同批 4 条中文/方言音频共 31s，预热后稳态）：**

| 候选模型 | 中文准确率 | 中英混输 | 原生标点断句 | 仅 ASR (RTF) | ASR+VAD+标点 (RTF) | 显存增量 | 结论 |
|---|---|---|---|---|---|---|---|
| ✅ **seaco_paraformer_large** (`data/iic/`) | 好（川话/河南话准确） | ✅ 正确 | ❌ 需外挂 ct-punc | **0.134** | **0.329** | ~2.04 GB | **最优选**（准确率最高，挂载标点后自然） |
| ❌ FireRedASR2-CTC int8 (`data/fire-red/`) | 好 | ❌ Monday→"MOAY TOAY" | ❌ | 0.52 (CPU) | — | — | 否决：中英混输有错字，CTC-only 裁剪版丢失解码器 |
| ❌ whisper-small fp16 (`data/whisper/`) | 差：“锅意想”“优寿”“六岗”等错字多 | 一般 | ✅ 有 | 0.120 | — | ~0.5 GB | 否决：中文错字率不可接受 |

**显存占用实测（GTX 1050 Ti，进程级）：**
- `seaco_paraformer` 主模型：~956 MB
- `fsmn-vad` 切分模型：~1 MB
- `ct-punc` 标点模型：~1,085 MB
- **全栈合计**：**~2,042 MB 分配 / 2,190 MB 预留**（稳态 RSS 约 3.8 GB，1050 Ti 剩余 ~1.9 GB 裕量）

**已清理的无用 ASR 模型（2026-08）：**
- 删除 `data/fire-red/`（FireRedASR2，742 MB）
- 删除 `data/whisper/`（Whisper 缓存 + small.pt，462 MB）

---

### 3. 目标检测 (Vision) 选型
* 选定 **`YOLO11s`**（19 MB，显存占用约 25 MB，COCO mAP 47.0%）。
* **选定理由**：在 GPU 服务器上相比 Nano 版本（39.5% mAP）带来大幅精度提升（+7.5 mAP），单帧延迟依然稳定在 18~19ms（50+ FPS），是性价比最高的中台视觉模型。
* **已清理的冗余视觉权重（2026-08）**：
  * 删除 `yolo11n.pt`、`yolo26n.pt`、`yolo26s.pt`、`yoloe-11s-seg.pt`、`yoloe-11s-seg-pf.pt`、`mobile_sam.pt`。

---

### 4. 文本重排 (Rerank) 选型 —— 选定 `BAAI/bge-reranker-v2-m3`（2026-08）

**实测候选对比数据（GTX 1050 Ti 硬件实测）：**

| 候选模型与量化规格 | 权重体积 | GPU 显存占用 | 单次推理延迟 (P50) | 打分区分度 (命中/未命中) | 评测结论 |
|---|---|---|---|---|---|
| ✅ **`bge-reranker-v2-m3` (原生 FP16)** | **1.10 GB** | **1,092 MiB (~1.07 GB)** | **76.2 ms** | **`0.9800` / `0.00010`** | 🏆 **最优选（精度最高、支持 8K 长文本、分辨率极高）** |
| ❌ `bge-reranker-v2-m3` (4-bit NF4) | 418 MB | 1,159 MiB (~1.13 GB) | 78.3 ms | `0.9625` / `0.00014` | 否决：Pascal 架构下需额外开辟反量化缓冲区，显存不降反升 |
| ❌ `bge-reranker-v2-m3` (8-bit INT8) | 606 MB | 1,308 MiB (~1.28 GB) | 205.4 ms | `0.9799` / `0.00008` | 否决：缺乏 INT8 Tensor Core，算力惩罚导致延迟飙升 3 倍 |
| ❌ `bge-reranker-base` (原生 FP16) | 550 MB | 539 MiB (~0.53 GB) | 23.8 ms | `0.3535` / `0.00004` | 否决：打分区分度较内敛，最大长度受限在 512 tokens |

**选定理由与归档说明（2026-08）：**
1. **为什么选择原生 FP16 而非 4-bit/8-bit 量化**：
   * 实测证明，对于 5.6 亿参数的 Reranker，4-bit 量化虽缩减了静态文件大小，但 CUDA 计算时需开辟中间显存池，在 GTX 1050 Ti 上运行时显存（1159MB）反而比原生 FP16（1092MB）更多；且 8-bit 量化因缺乏硬件 INT8 单元导致延迟飙升 3 倍。
   * 原生 FP16 在 1050 Ti 上显存仅占 **~1.07 GB**，与 ASR 全栈（2.19GB）合并加载后总显存为 **~3.28 GB / 4.0 GB**，依然保留 **~0.7 GB 安全余量**，完全不会 OOM。
2. **已清理的冗余权重（2026-08）**：
   * 删除 `data/BAAI/bge-reranker-base`（552 MB）
   * 删除 `data/BAAI/bge-reranker-v2-m3-GGUF`（1.1 GB）
   * 将 `data/BAAI/bge-reranker-v2-m3` 权重无损转存为 FP16，精简至 **1.1 GB**。
