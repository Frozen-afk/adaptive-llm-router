"""FastAPI application: OpenAI-compatible proxy, health, stats and static pages."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .providers import ProviderError
from .service import RequestError, RouterService, should_bypass_cache


def _error(status_code: int, message: str, error_type: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": error_type, "param": None, "code": None}},
    )


def _no_cache_file(path: Path) -> FileResponse:
    if not path.exists():
        return JSONResponse(status_code=404, content={"error": {"message": f"Page not found: {path.name}", "type": "not_found"}})
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


def create_app(settings: Settings | None = None, service: RouterService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    owns_service = service is None
    svc = service if service is not None else RouterService(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if owns_service:
            await svc.aclose()

    app = FastAPI(
        title="Adaptive LLM Router and Semantic Cache",
        description="OpenAI-compatible proxy with semantic caching and complexity routing.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.service = svc

    origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=["x-router-cache", "x-router-model", "x-router-route", "x-router-routing-ms", "x-router-latency-ms"],
        )

    static_dir = settings.static_dir
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/", include_in_schema=False)
    async def demo_page():
        return _no_cache_file(static_dir / "index.html")

    @app.get("/dashboard", include_in_schema=False)
    async def dashboard_page():
        return _no_cache_file(static_dir / "dashboard.html")

    @app.get("/health")
    async def health() -> dict:
        return {
            "status": "ok",
            "provider": svc.provider.name,
            "offline": bool(getattr(svc.provider, "is_mock", False)),
            "router_backend": svc.router.backend.name,
            "cache_enabled": settings.cache_enabled,
            "models": {
                "auto": settings.auto_model,
                "small": settings.small_model,
                "strong": settings.strong_model,
            },
        }

    @app.get("/v1/models")
    async def list_models() -> dict:
        ids: list[str] = []
        for model_id in (settings.auto_model, settings.small_model, settings.strong_model):
            if model_id not in ids:
                ids.append(model_id)
        return {
            "object": "list",
            "data": [
                {"id": model_id, "object": "model", "created": 0, "owned_by": "adaptive-router"}
                for model_id in ids
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except Exception:
            return _error(400, "Request body must be valid JSON.")
        try:
            response, headers = await svc.complete(
                body,
                cache_bypass=should_bypass_cache(request.headers.get("x-router-cache")),
            )
        except RequestError as exc:
            return _error(exc.status_code, str(exc))
        except ProviderError as exc:
            return _error(exc.status_code, str(exc), "upstream_error")
        except Exception as exc:  # keep the proxy's error shape predictable
            return _error(500, f"Internal proxy error: {type(exc).__name__}", "server_error")
        return JSONResponse(content=response, headers=headers)

    @app.post("/admin/cache/clear")
    async def clear_cache() -> dict:
        svc.clear_cache()
        return {"cleared": True, "cache": svc.cache.stats()}

    @app.get("/stats")
    async def stats() -> JSONResponse:
        return JSONResponse(content=svc.stats(), headers={"Cache-Control": "no-store"})

    return app
