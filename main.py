import json
import logging

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

import config
from convert.anthropic_request import build_anthropic_payload
from convert.anthropic_response import (
    anthropic_response_to_responses,
    assistant_message_from_anthropic,
)
from convert.anthropic_streaming import stream_anthropic_to_responses
from convert.messages import build_messages
from convert.request import build_chat_payload
from convert.response import (
    assistant_message_from_chat,
    assistant_message_from_output,
    chat_response_to_responses,
)
from convert.streaming import stream_chat_to_responses
from convert.utils import uid
from providers import detect_provider, get_provider_profile
from store.context import conversation_store
from upstream.client import STREAM_READ_ERRORS, UpstreamClient

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("codex-switch")

app = FastAPI(title="codex-switch", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

upstream_client = UpstreamClient(max_retries=config.UPSTREAM_MAX_RETRIES)


def _is_anthropic() -> bool:
    return config.UPSTREAM_PROTOCOL == "anthropic"


def _upstream_api_key() -> str:
    return config.ANTHROPIC_API_KEY if _is_anthropic() else config.API_KEY


def _openai_auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {config.API_KEY}", "Content-Type": "application/json"}


def _anthropic_auth_headers() -> dict[str, str]:
    return {
        "x-api-key": config.ANTHROPIC_API_KEY,
        "anthropic-version": config.ANTHROPIC_VERSION,
        "Content-Type": "application/json",
    }


def _upstream_auth_headers() -> dict[str, str]:
    return _anthropic_auth_headers() if _is_anthropic() else _openai_auth_headers()


def _upstream_url() -> str:
    if _is_anthropic():
        return f"{config.ANTHROPIC_BASE_URL.rstrip('/')}/v1/messages"
    profile = get_provider_profile(config.BASE_URL)
    path = profile.chat_completions_path().lstrip("/")
    return f"{config.BASE_URL.rstrip('/')}/{path}"


def _build_upstream_payload(body: dict) -> dict:
    if _is_anthropic():
        return build_anthropic_payload(body)
    return build_chat_payload(body)


def _persist_conversation(
    body: dict,
    response_id: str,
    request_messages: list[dict],
    assistant_msg: dict | None,
) -> None:
    if not conversation_store.should_store(body):
        return
    if assistant_msg is None:
        return
    messages = list(request_messages)
    messages.append(assistant_msg)
    parent_id = body.get("previous_response_id")
    conversation_store.save(response_id, messages, parent_id=parent_id)
    log.debug("saved conversation %s (%d messages)", response_id, len(messages))


@app.middleware("http")
async def proxy_auth_middleware(request: Request, call_next):
    if not config.PROXY_API_KEY:
        return await call_next(request)
    if request.url.path == "/health":
        return await call_next(request)
    auth = request.headers.get("Authorization", "")
    if auth != f"Bearer {config.PROXY_API_KEY}":
        return JSONResponse({"error": "Unauthorized"}, status_code=401)
    return await call_next(request)


@app.post("/v1/responses")
async def handle_responses(request: Request):
    if not _upstream_api_key():
        key_name = "ANTHROPIC_API_KEY" if _is_anthropic() else "API_KEY"
        raise HTTPException(500, f"{key_name} is not set")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(400, "Request body is not valid JSON")

    log.info(
        "request protocol=%s model=%s stream=%s tools=%s prev=%s store=%s",
        config.UPSTREAM_PROTOCOL,
        body.get("model"),
        body.get("stream"),
        bool(body.get("tools")),
        body.get("previous_response_id"),
        body.get("store", True),
    )

    _, request_messages = build_messages(body)
    upstream_payload = _build_upstream_payload(body)
    response_id = uid("resp")
    is_stream = upstream_payload.get("stream", False)
    model = upstream_payload["model"]
    url = _upstream_url()
    headers = _upstream_auth_headers()

    if is_stream:
        def on_complete(output: list[dict]):
            assistant_msg = assistant_message_from_output(output)
            _persist_conversation(body, response_id, request_messages, assistant_msg)

        async def event_generator():
            try:
                async for upstream in upstream_client.stream_post(url, json=upstream_payload, headers=headers):
                    if upstream.status_code != 200:
                        err = await upstream.aread()
                        log.error("upstream error %d: %s", upstream.status_code, err[:300])
                        yield (
                            f"event: error\n"
                            f"data: {json.dumps({'type': 'error', 'code': upstream.status_code, 'message': err.decode()})}\n\n"
                        )
                        return
                    stream_fn = stream_anthropic_to_responses if _is_anthropic() else stream_chat_to_responses
                    async for chunk in stream_fn(upstream, response_id, model, on_complete=on_complete):
                        yield chunk
            except STREAM_READ_ERRORS as exc:
                log.warning("unhandled upstream stream read error: %s", exc)
                yield (
                    f"event: response.failed\n"
                    f"data: {json.dumps({'type': 'response.failed', 'response': {'id': response_id, 'status': 'failed', 'error': {'type': 'upstream_error', 'code': type(exc).__name__, 'message': str(exc)}}}, ensure_ascii=False)}\n\n"
                )
            except Exception:
                log.exception("stream event generator failed")
                yield (
                    f"event: error\n"
                    f"data: {json.dumps({'type': 'error', 'code': 'internal_error', 'message': 'stream processing failed'})}\n\n"
                )

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    resp = await upstream_client.post(url, json=upstream_payload, headers=headers)
    if resp.status_code != 200:
        raise HTTPException(resp.status_code, resp.text)

    if _is_anthropic():
        anthropic_resp = resp.json()
        result = anthropic_response_to_responses(anthropic_resp, response_id)
        _persist_conversation(
            body, response_id, request_messages, assistant_message_from_anthropic(anthropic_resp)
        )
    else:
        chat_resp = resp.json()
        result = chat_response_to_responses(chat_resp, response_id)
        _persist_conversation(
            body, response_id, request_messages, assistant_message_from_chat(chat_resp)
        )
    return JSONResponse(result)


@app.get("/health")
async def health():
    base = config.ANTHROPIC_BASE_URL if _is_anthropic() else config.BASE_URL
    return {
        "status": "ok",
        "upstream_protocol": config.UPSTREAM_PROTOCOL,
        "upstream_base_url": base,
        "provider": detect_provider(base),
        "default_model": config.DEFAULT_MODEL,
        "reasoning_model": config.REASONING_MODEL,
        "api_key_set": bool(_upstream_api_key()),
        "proxy_auth_enabled": bool(config.PROXY_API_KEY),
        "upstream_max_retries": config.UPSTREAM_MAX_RETRIES,
        "conversation_store_size": conversation_store.size,
    }


@app.get("/v1/models")
async def list_models():
    if not _upstream_api_key():
        raise HTTPException(500, "API key is not set")

    if _is_anthropic():
        return JSONResponse({
            "object": "list",
            "data": [{"id": config.DEFAULT_MODEL, "object": "model", "owned_by": "codex-switch"}],
        })

    fallback = {
        "object": "list",
        "data": [{"id": config.DEFAULT_MODEL, "object": "model", "owned_by": "codex-switch"}],
    }
    url = f"{config.BASE_URL.rstrip('/')}/models"
    try:
        resp = await upstream_client.get(url, headers=_openai_auth_headers())
        if resp.status_code == 200:
            return JSONResponse(resp.json())
    except Exception as exc:
        log.warning("upstream /models failed: %s", exc)
    return JSONResponse(fallback)


def run():
    log.info(
        "Starting codex-switch on http://0.0.0.0:%d (protocol=%s)",
        config.PORT, config.UPSTREAM_PROTOCOL,
    )
    uvicorn.run("main:app", host="0.0.0.0", port=config.PORT, reload=False)


if __name__ == "__main__":
    run()
