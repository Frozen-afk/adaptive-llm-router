"""FastAPI application: OpenAI-compatible proxy, health, stats and static pages."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .config import Settings
from .providers import ProviderError
from .service import RequestError, RouterService, should_bypass_cache

logger = logging.getLogger(__name__)


class _BodyTooLarge(Exception):
    pass


class MaxBodySizeMiddleware:
    """Reject request bodies above ``max_bytes`` with a 413 JSON error."""

    def __init__(self, app, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max(0, int(max_bytes))
        self.enabled = self.max_bytes > 0

    async def _reject(self, send) -> None:
        body = json.dumps(
            {
                "error": {
                    "message": f"Request body exceeds the {self.max_bytes} byte limit.",
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                }
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http" or not self.enabled:
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    await self._reject(send)
                    return
            except ValueError:
                pass
        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    raise _BodyTooLarge()
            return message

        async def tracking_send(message) -> None:
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if response_started:
                raise
            await self._reject(tracking_send)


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

    # Starlette wraps the last-added middleware outermost. Add the body limit
    # first so CORS stays outermost and 413 responses keep CORS headers.
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=settings.max_request_bytes)
    origins = [origin.strip() for origin in settings.cors_origins.split(",") if origin.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
            expose_headers=[
                "x-router-cache", "x-router-model", "x-router-route",
                "x-router-routing-ms", "x-router-latency-ms", "x-router-fallback-from",
            ],
        )

    static_dir = settings.static_dir
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    def admin_authorized(request: Request) -> bool:
        expected = settings.admin_api_key
        if not expected:
            return True
        candidate = request.headers.get("x-admin-key")
        if not candidate:
            authorization = request.headers.get("authorization", "")
            if authorization.lower().startswith("bearer "):
                candidate = authorization[7:].strip()
        if not candidate:
            return False
        return secrets.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))

    def admin_error() -> JSONResponse:
        response = _error(401, "Admin authentication required.", "authentication_error")
        response.headers["WWW-Authenticate"] = "Bearer"
        return response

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
            "cache_backend": (settings.cache_backend or "memory").strip().lower(),
            "cache_embedder": svc.embedder.name,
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
        threshold_override: float | None = None
        raw_threshold = request.headers.get("x-router-threshold")
        if raw_threshold is not None and raw_threshold.strip() != "":
            if settings.allow_threshold_header is None:
                threshold_allowed = (not settings.admin_api_key) or admin_authorized(request)
            elif settings.allow_threshold_header:
                threshold_allowed = True
            else:
                threshold_allowed = admin_authorized(request) if settings.admin_api_key else False
            if not threshold_allowed:
                return _error(
                    403,
                    "x-router-threshold requires admin authentication or ALLOW_THRESHOLD_HEADER=true.",
                    "authentication_error" if settings.admin_api_key else "permission_error",
                )
            try:
                threshold_override = float(raw_threshold)
            except ValueError:
                return _error(400, "x-router-threshold must be a number between 0 and 1.")
            if not 0.0 <= threshold_override <= 1.0:
                return _error(400, "x-router-threshold must be between 0 and 1.")
        cache_bypass = should_bypass_cache(request.headers.get("x-router-cache"))
        if isinstance(body, dict) and body.get("stream") is True:
            try:
                events, headers = await svc.stream_complete(
                    body,
                    cache_bypass=cache_bypass,
                    router_threshold=threshold_override,
                )
            except RequestError as exc:
                return _error(exc.status_code, str(exc))
            except ProviderError as exc:
                return _error(exc.status_code, str(exc), "upstream_error")
            except Exception as exc:
                logger.exception("Unhandled error in streaming /v1/chat/completions")
                return _error(500, f"Internal proxy error: {type(exc).__name__}", "server_error")
            stream_headers = {
                **headers,
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            }
            return StreamingResponse(events, media_type="text/event-stream", headers=stream_headers)
        try:
            response, headers = await svc.complete(
                body,
                cache_bypass=cache_bypass,
                router_threshold=threshold_override,
            )
        except RequestError as exc:
            return _error(exc.status_code, str(exc))
        except ProviderError as exc:
            return _error(exc.status_code, str(exc), "upstream_error")
        except Exception as exc:  # keep the proxy's error shape predictable
            logger.exception("Unhandled error in /v1/chat/completions")
            return _error(500, f"Internal proxy error: {type(exc).__name__}", "server_error")
        return JSONResponse(content=response, headers=headers)

    @app.post("/admin/cache/clear")
    async def clear_cache(request: Request):
        if not admin_authorized(request):
            return admin_error()
        await asyncio.to_thread(svc.clear_cache)
        cache_stats = await asyncio.to_thread(svc.cache.stats)
        return {"cleared": True, "cache": cache_stats}

    @app.get("/stats")
    async def stats(request: Request):
        if not admin_authorized(request):
            return admin_error()
        content = await asyncio.to_thread(svc.stats)
        return JSONResponse(content=content, headers={"Cache-Control": "no-store"})

    return app
