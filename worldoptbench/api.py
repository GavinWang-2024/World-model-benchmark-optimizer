"""FastAPI front end for `worldserve`: the same queue, batching, cache, safety screen and metrics as the
standard-library server, with Pydantic request validation, an OpenAPI schema (/docs) and async handling.

    worldserve --model wan --stack recommended --api fastapi --port 8000
    # or, from Python:  uvicorn.run(create_app(server), port=8000)

Status codes match the standard-library server: 200 ok, 400 bad request, 413 too large, 422 refused by the
safety policy, 429 queue full, 503 stopped, 500 model error. (FastAPI's own validation errors are mapped to 400
so that 422 keeps one meaning.) Needs `pip install fastapi uvicorn`; the core package does not.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Annotated, Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from worldoptbench.metrics_export import render as render_metrics
from worldoptbench.safety import SafetyRefusal
from worldoptbench.serve import _MAX_BODY_BYTES, ServerBusy, ServerStopped, WorldModelServer


class GenerateRequest(BaseModel):
    """Fields of POST /generate. Arrays travel as {"npy_b64": "..."} exactly as in the standard-library server."""

    model_config = ConfigDict(extra="forbid")

    prompt: str | None = Field(None, max_length=20000)
    horizon: float | None = Field(None, gt=0, le=3600, description="seconds of video to generate")
    seed: int | None = None
    init_frame: Any = None
    init_video: Any = None
    actions: Any = None
    context_actions: Any = None
    params: dict[str, Any] | None = None
    format: str | None = Field(None, pattern="^(png|npy)$")


def create_app(server: WorldModelServer, *, timeout: float = 600.0) -> FastAPI:
    """An ASGI app in front of a started `WorldModelServer`."""
    app = FastAPI(title="worldserve", version="0.1.0", description="A world model with an optimization stack, served over HTTP.")

    @app.exception_handler(RequestValidationError)
    async def _bad_request(_: Request, error: RequestValidationError) -> JSONResponse:
        return JSONResponse({"error": "invalid request", "detail": [{"loc": e["loc"], "msg": e["msg"]} for e in error.errors()]}, status_code=400)

    @app.middleware("http")
    async def _limit_body(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if int(request.headers.get("content-length") or 0) > _MAX_BODY_BYTES:
            return JSONResponse({"error": f"body larger than {_MAX_BODY_BYTES} bytes"}, status_code=413)
        return await call_next(request)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "queue_depth": server._queue.qsize()}

    @app.get("/info")
    def info() -> dict[str, Any]:
        return server.info()

    @app.get("/profile")
    def profile() -> dict[str, Any]:
        return server.profile()

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(render_metrics(server), media_type="text/plain; version=0.0.4; charset=utf-8")

    def _review_call(call: Callable[[], Any]) -> JSONResponse:
        try:
            return JSONResponse(call())
        except LookupError as error:  # KeyError (unknown id) or review not enabled
            return JSONResponse({"error": "no such held request" if isinstance(error, KeyError) else str(error)}, status_code=404)
        except PermissionError as error:
            return JSONResponse({"error": str(error)}, status_code=403)

    @app.get("/review")
    def review_list(x_review_token: Annotated[str | None, Header()] = None) -> JSONResponse:
        return _review_call(lambda: {"pending": server.review_pending(x_review_token)})

    @app.post("/review/{request_id}/{action}")
    def review_decide(request_id: str, action: str, x_review_token: Annotated[str | None, Header()] = None) -> JSONResponse:
        if action not in ("approve", "deny"):
            return JSONResponse({"error": f"no action {action!r}"}, status_code=404)
        return _review_call(lambda: server.review_decide(x_review_token, request_id, action == "approve"))

    @app.get("/held/{request_id}")
    def held(request_id: str) -> JSONResponse:
        return _review_call(lambda: server.held_status(request_id))

    @app.post("/generate")
    async def generate(body: GenerateRequest) -> JSONResponse:
        request = body.model_dump(exclude_none=True)
        try:
            future = server.submit(request)  # screens the prompt (422), checks the cache, queues (429)
            result = await asyncio.wait_for(asyncio.wrap_future(future), timeout)
            return JSONResponse(result)
        except SafetyRefusal as error:
            d = error.decision
            if d.review:
                return JSONResponse({"status": "held_for_review", "id": error.review_id, "category": d.category, "rule": d.rule, "reason": d.reason}, status_code=202)
            return JSONResponse({"error": "refused by the safety policy", "category": d.category, "rule": d.rule, "reason": d.reason}, status_code=422)
        except ServerBusy as error:
            return JSONResponse({"error": str(error)}, status_code=429)
        except ServerStopped as error:
            return JSONResponse({"error": str(error)}, status_code=503)
        except (ValueError, TypeError, KeyError) as error:
            return JSONResponse({"error": f"{type(error).__name__}: {error}"}, status_code=400)
        except TimeoutError:
            return JSONResponse({"error": f"no result within {timeout:g} s"}, status_code=504)
        except Exception as error:  # noqa: BLE001
            return JSONResponse({"error": f"{type(error).__name__}: {error}"}, status_code=500)

    return app
