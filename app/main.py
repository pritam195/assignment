"""FastAPI application factory, middleware, logging, and global error handlers."""

from contextlib import asynccontextmanager
import logging
import sqlite3
import time
from typing import AsyncIterator
import uuid

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import router
from app.config import get_settings
from app.db.schema import init_db
from app.models.schemas import ErrorDetail, ErrorResponse
from app.services.llm_client import LLMError

logger = logging.getLogger(__name__)


def _configure_logging(level_name: str) -> None:
    """Configure root logging once at startup."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def _error_response(
    *,
    status_code: int,
    error_type: str,
    message: str,
    request: Request,
    details: object = None,
) -> JSONResponse:
    """Build a uniform JSON error response matching `ErrorResponse`."""
    request_id = getattr(request.state, "request_id", None)
    body = ErrorResponse(
        error=ErrorDetail(
            code=status_code,
            type=error_type,
            message=message,
            request_id=request_id,
            details=details,
        )
    )
    return JSONResponse(status_code=status_code, content=body.model_dump())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging and ensure SQLite schema exists on startup."""
    settings = get_settings()
    _configure_logging(settings.log_level)
    init_db(settings.database_path)
    logger.info(
        "Started %s (provider=%s, db=%s)",
        settings.app_name,
        settings.llm_provider,
        settings.database_path,
    )
    yield
    logger.info("Shutting down %s", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Conversational Movie Assistant POC combining structured SQLite "
            "retrieval over the TMDB 5000 dataset with grounded LLM responses."
        ),
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next):
        """Assign a request ID and log method, path, status code, and latency."""
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        request.state.request_id = request_id
        start = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %d (%.2f ms) [req=%s]",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        type_map = {
            400: "bad_request",
            404: "not_found",
            405: "method_not_allowed",
        }
        error_type = type_map.get(exc.status_code, "http_error")
        return _error_response(
            status_code=exc.status_code,
            error_type=error_type,
            message=str(exc.detail),
            request=request,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return _error_response(
            status_code=422,
            error_type="validation_error",
            message="Request validation failed.",
            request=request,
            details=jsonable_encoder(exc.errors()),
        )

    @app.exception_handler(ValueError)
    async def value_error_handler(
        request: Request, exc: ValueError
    ) -> JSONResponse:
        return _error_response(
            status_code=400,
            error_type="bad_request",
            message=str(exc),
            request=request,
        )

    @app.exception_handler(LLMError)
    async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
        logger.error("Upstream LLM failure: %s", exc)
        return _error_response(
            status_code=502,
            error_type="bad_gateway",
            message=f"Upstream LLM error: {exc}",
            request=request,
        )

    @app.exception_handler(sqlite3.Error)
    async def sqlite_error_handler(
        request: Request, exc: sqlite3.Error
    ) -> JSONResponse:
        logger.exception("SQLite database error")
        return _error_response(
            status_code=500,
            error_type="database_error",
            message="A database error occurred while processing the request.",
            request=request,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled server exception")
        return _error_response(
            status_code=500,
            error_type="internal_server_error",
            message="An unexpected internal error occurred.",
            request=request,
        )

    app.include_router(router)
    return app


app = create_app()
