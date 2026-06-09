import logging

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import config
from providers import detect_provider
from router.backend import load_backends, reset_registry
from router.handler import ProxyHandler, auth_headers
from router.selector import Selector
from store.context import conversation_store
from upstream.client import UpstreamClient

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("codex-switch")

app = FastAPI(title="codex-switch", version="0.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

upstream_client = UpstreamClient(max_retries=config.UPSTREAM_MAX_RETRIES)
selector = Selector()
proxy_handler = ProxyHandler(upstream_client, selector)


def _reload_backends() -> None:
    reset_registry()
    global selector, proxy_handler
    selector = Selector()
    proxy_handler = ProxyHandler(upstream_client, selector)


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


async def _parse_json(request: Request) -> dict:
    try:
        return await request.json()
    except Exception:
        raise HTTPException(400, "Request body is not valid JSON")


@app.post("/v1/responses")
async def handle_responses(request: Request):
    body = await _parse_json(request)
    log.info(
        "responses model=%s stream=%s tools=%s",
        body.get("model"), body.get("stream"), bool(body.get("tools")),
    )
    return await proxy_handler.handle("responses", body)


@app.post("/v1/chat/completions")
async def handle_chat_completions(request: Request):
    body = await _parse_json(request)
    log.info("chat_completions model=%s stream=%s", body.get("model"), body.get("stream"))
    return await proxy_handler.handle("chat", body)


@app.post("/v1/messages")
async def handle_messages(request: Request):
    body = await _parse_json(request)
    log.info("messages model=%s stream=%s", body.get("model"), body.get("stream"))
    return await proxy_handler.handle("anthropic", body)


@app.get("/health")
async def health():
    registry = load_backends()
    backends_info = [
        {
            "name": b.name,
            "url": b.url,
            "protocol": b.protocol,
            "models": [
                {
                    "id": s.name,
                    "context_window": s.context_window,
                    "vision": s.vision,
                }
                for s in b.model_specs
            ],
            "keys_count": len(b.keys),
            "strategy": b.strategy,
        }
        for b in registry.backends
    ]
    default = registry.default
    return {
        "status": "ok",
        "version": "0.5.0",
        "backends": backends_info,
        "default_backend": default.name,
        "upstream_protocol": default.protocol,
        "upstream_base_url": default.url,
        "provider": detect_provider(default.url),
        "default_model": config.DEFAULT_MODEL,
        "reasoning_model": config.REASONING_MODEL,
        "proxy_auth_enabled": bool(config.PROXY_API_KEY),
        "upstream_max_retries": config.UPSTREAM_MAX_RETRIES,
        "conversation_store_size": conversation_store.size,
        "multi_backend": len(registry.backends) > 1 or registry.backends[0].name != "env-default",
        "auto_pool": {
            "strategy": registry.auto_pool.strategy,
            "models": registry.auto_pool.models or "all",
        },
    }


@app.get("/v1/models")
async def list_models():
    registry = load_backends()
    data = registry.all_model_metadata()
    if not data:
        data = [
            {
                "id": config.DEFAULT_MODEL,
                "object": "model",
                "owned_by": "codex-switch",
                "context_window": 128000,
                "vision": False,
            }
        ]
    return JSONResponse({"object": "list", "data": data})


def run():
    _reload_backends()
    registry = load_backends()
    log.info(
        "Starting codex-switch on http://0.0.0.0:%d (%d backend(s), default=%s)",
        config.PORT, len(registry.backends), registry.default.name,
    )
    uvicorn.run("main:app", host="0.0.0.0", port=config.PORT, reload=False)


if __name__ == "__main__":
    run()
