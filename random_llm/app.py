"""FastAPI server assembling OpenAI, Anthropic, and Google Gemini compatible endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response

from . import __version__
from .anthropic_api import (
    anthropic_model_info,
    anthropic_model_list,
    build_anthropic_router,
    is_anthropic_request,
)
from .common import (
    BUILTIN_MODEL_IDS,
    BUILTIN_MODELS,
    BUILTIN_MODEL_MAP,
    DEFAULT_MODEL,
    EMBED_MODEL,
    FLASH_MODEL,
    FLASH_TPS_MULTIPLIER,
    IMAGE_MODEL,
    ServerSettings,
    effective_tps,
    resolve_thinking,
)
from .google_api import build_google_router
from .openai_api import build_openai_router
from .vocab import Vocab, load_vocab

# Re-export key symbols for backward compatibility with CLI and tests
_effective_tps = effective_tps
_resolve_thinking = resolve_thinking

__all__ = [
    "BUILTIN_MODEL_IDS",
    "BUILTIN_MODELS",
    "DEFAULT_MODEL",
    "EMBED_MODEL",
    "FLASH_MODEL",
    "FLASH_TPS_MULTIPLIER",
    "IMAGE_MODEL",
    "ServerSettings",
    "_effective_tps",
    "_resolve_thinking",
    "create_app",
]


def create_app(settings: ServerSettings | None = None, vocab: Vocab | None = None) -> FastAPI:
    """Create the multi-protocol Random Token LLM FastAPI app."""
    cfg = settings or ServerSettings()
    loaded_vocab = vocab or load_vocab(cfg.vocab_spec)

    app = FastAPI(title="RandomLLM", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.settings = cfg
    app.state.vocab = loaded_vocab

    _landing_html = (Path(__file__).parent / "landing.html").read_text(encoding="utf-8")
    _favicon_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
        "<defs>"
        '<linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#7c5cff"/>'
        '<stop offset="50%" stop-color="#00e5ff"/>'
        '<stop offset="100%" stop-color="#ff3d9a"/>'
        "</linearGradient>"
        "</defs>"
        '<rect x="1" y="1" width="30" height="30" rx="9" fill="url(#g)"/>'
        '<rect x="7" y="7" width="18" height="18" rx="4.5" fill="#05060b"/>'
        "</svg>"
    )

    @app.get("/", include_in_schema=False)
    async def landing() -> HTMLResponse:
        return HTMLResponse(_landing_html)

    @app.get("/favicon.svg", include_in_schema=False)
    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(
            content=_favicon_svg,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "vocab": loaded_vocab.name,
            "vocab_size": loaded_vocab.size,
            "protocols": ["openai", "anthropic", "google"],
        }

    # --- Shared /v1/models endpoints (auto-format for Anthropic vs OpenAI clients) ---
    @app.get("/v1/models")
    @app.get("/models")
    @app.get("/model")
    async def list_models(request: Request) -> dict[str, Any]:
        if is_anthropic_request(request):
            return anthropic_model_list()
        return {"object": "list", "data": list(BUILTIN_MODELS)}

    @app.get("/v1/models/{model_id:path}")
    @app.get("/models/{model_id:path}")
    @app.get("/model/{model_id:path}")
    async def retrieve_model(model_id: str, request: Request) -> Any:
        model = BUILTIN_MODEL_MAP.get(model_id)
        if model is None:
            if is_anthropic_request(request):
                return JSONResponse(
                    status_code=404,
                    content={
                        "type": "error",
                        "error": {
                            "type": "not_found_error",
                            "message": f"model: {model_id}",
                        },
                    },
                )
            return JSONResponse(
                status_code=404,
                content={
                    "error": {
                        "message": f"The model '{model_id}' does not exist",
                        "type": "invalid_request_error",
                        "param": "model",
                        "code": "model_not_found",
                    }
                },
            )
        if is_anthropic_request(request):
            return anthropic_model_info(model_id)
        return model

    app.include_router(build_openai_router(cfg, loaded_vocab))
    app.include_router(build_anthropic_router(cfg, loaded_vocab))
    app.include_router(build_google_router(cfg, loaded_vocab))

    return app
