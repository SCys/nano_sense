from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from api_audio_transcriptions import router as audio_router
from api_audio_synthesis import router as synthesis_router
from api_vision_detection import router as vision_router
from api_rerank import router as rerank_router
from config import config


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Server starting...")
    yield
    logger.info("Server shutting down...")


app = FastAPI(title="NanoSense API", description="Lightweight Multi-Modal AI Inference Gateway", version="0.1.0", lifespan=lifespan)

# Intranet browser clients (e.g. digital person studio on :5021) call :5015 directly.
# 可通过环境变量 CORS_ALLOW_ORIGINS（逗号分隔）或 main.toml [general].cors_allow_origins 收紧来源。
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.get_cors_allow_origins(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=[
        "X-Request-ID",
        "X-Audio-Duration-Seconds",
        "X-Audio-Sample-Rate",
        "Content-Disposition",
    ],
)

# 注册路由
app.include_router(audio_router, prefix="/v1/audio")
app.include_router(synthesis_router, prefix="/v1/audio")
app.include_router(vision_router, prefix="/v1/vision")
app.include_router(rerank_router, prefix="/v1")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
