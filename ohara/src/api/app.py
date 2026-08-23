"""
FastAPI application with CORS, exception handlers, and ML model preloading.

Mounts all API routes and loads heavy ML models at startup
so first requests don't pay the cold-start penalty.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from src.api.routes import router
from src.logging_config import setup_logging


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload ML models on startup, clean up on shutdown."""
    setup_logging()
    logger.info("Loading ML models...")
    _preload_models()
    logger.info("Ohara API ready")
    yield
    logger.info("Ohara API shutting down")


def _preload_models() -> None:
    """Load embedding, reranker, and NLI models into memory."""
    from src.storage.embedder import embed_text
    embed_text("warmup")

    from src.retrieval.reranker import _get_model as get_reranker
    get_reranker()

    from src.generation.faithfulness import _get_model as get_nli
    get_nli()


app = FastAPI(
    title="Ohara",
    description="AI-powered internal documentation search",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
    """Return 400 for validation errors with a helpful message."""
    logger.warning("Validation error: {}", exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return 500 for unhandled errors with a safe message."""
    logger.error("Unhandled error on {}: {}", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."},
    )


app.include_router(router, prefix="/api")
