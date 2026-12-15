import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from controller.config import Settings, from_env
from controller.lifecycle import ControlError, Lifecycle, ModelWorker
from controller.logit_filter import LogitFilter
from controller.proxy import HttpxUpstream, proxy_openai
from controller.schemas import HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("controller")


def create_app(
    settings: Settings | None = None,
    worker: ModelWorker | None = None,
    upstream: Any = None,
    logit_filter: LogitFilter | None = None,
) -> FastAPI:
    resolved = settings if settings is not None else from_env()
    lifecycle = Lifecycle(resolved, worker)
    opener = upstream if upstream is not None else HttpxUpstream(resolved.strata_base_url)
    active_filter = (
        logit_filter
        if logit_filter is not None
        else (
            LogitFilter(
                resolved.tokenizer_dir,
                mode=resolved.logit_filter_mode,
                bias=resolved.logit_filter_bias,
            )
            if resolved.logit_filter_enabled
            else None
        )
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if active_filter is not None and (active_filter.tokenizer_dir / "vocab.json").is_file():
            active_filter.ensure_loaded()
        logger.info(
            "Controller started; model=%s format=%s logit_filter=%s (not loaded until POST /control/load)",
            resolved.served_model_name,
            resolved.model_format,
            active_filter.mode if active_filter is not None else "off",
        )
        try:
            yield
        finally:
            await lifecycle.shutdown()
            aclose = getattr(opener, "aclose", None)
            if aclose is not None:
                await aclose()

    app = FastAPI(title="Strata runtime controller", lifespan=lifespan)
    app.state.lifecycle = lifecycle
    app.state.settings = resolved
    app.state.logit_filter = active_filter

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(controller="ok")

    @app.get("/control/status")
    async def control_status() -> JSONResponse:
        try:
            body = await lifecycle.status()
        except ControlError as exc:
            return _control_error(exc)
        return JSONResponse(body)

    @app.post("/control/load")
    async def control_load(request: Request) -> JSONResponse:
        try:
            await _require_empty_body(request)
            body = await lifecycle.load()
        except ControlError as exc:
            return _control_error(exc)
        return JSONResponse(body)

    @app.post("/control/unload")
    async def control_unload(request: Request) -> JSONResponse:
        try:
            await _require_empty_body(request)
            body = await lifecycle.unload()
        except ControlError as exc:
            return _control_error(exc)
        return JSONResponse(body)

    @app.api_route(
        "/v1",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        response_model=None,
    )
    @app.api_route(
        "/v1/{path:path}",
        methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"],
        response_model=None,
    )
    async def openai_proxy(request: Request, path: str = ""):
        return await proxy_openai(request, path, lifecycle, opener, logit_filter=active_filter)

    return app


async def _require_empty_body(request: Request) -> None:
    raw = await request.body()
    if not raw.strip():
        return
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ControlError(400, "BAD_REQUEST", "request body must be empty or {}") from exc
    if data != {}:
        raise ControlError(400, "BAD_REQUEST", "request body must be empty or {}")


def _control_error(exc: ControlError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )


def __getattr__(name: str) -> Any:
    if name == "app":
        return create_app()
    raise AttributeError(name)
