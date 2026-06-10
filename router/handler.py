"""Unified request handler: route, convert, forward."""

from __future__ import annotations

import json
import logging
from typing import AsyncIterator

import httpx
from fastapi import HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

import config
from convert.anthropic_request import build_anthropic_payload
from convert.anthropic_response import (
    anthropic_response_to_responses,
    assistant_message_from_anthropic,
)
from convert.anthropic_streaming import stream_anthropic_to_responses
from convert.chat_anthropic import (
    anthropic_request_to_chat,
    anthropic_response_to_chat,
    chat_request_to_anthropic,
    chat_response_to_anthropic,
    stream_anthropic_to_chat,
    stream_chat_to_anthropic,
)
from convert.messages import build_messages
from convert.request import build_chat_payload
from convert.response import (
    assistant_message_from_chat,
    assistant_message_from_output,
    chat_response_to_responses,
)
from convert.streaming import stream_chat_to_responses
from convert.utils import uid
from router.concurrency import concurrency_limiter
from router.pool import FAILOVER_STATUSES
from router.backend import CapabilityError, ModelNotFoundError
from router.request_analysis import is_context_overflow_error
from router.selector import RouteSelection, Selector
from store.context import conversation_store
from upstream.client import STREAM_READ_ERRORS, UpstreamClient

log = logging.getLogger("codex-switch")


def auth_headers(protocol: str, api_key: str) -> dict[str, str]:
    if protocol == "anthropic":
        return {
            "x-api-key": api_key,
            "anthropic-version": config.ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
    return {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}


def build_upstream_payload(selection: RouteSelection, body: dict) -> dict:
    client = selection.client_protocol
    backend_proto = selection.backend_protocol
    base_url = selection.backend.url

    if client == "responses":
        if backend_proto == "anthropic":
            return build_anthropic_payload(body, base_url=base_url)
        return build_chat_payload(body, base_url=base_url)

    if client == "chat":
        if backend_proto == "anthropic":
            return chat_request_to_anthropic(body)
        from providers import get_provider_profile
        profile = get_provider_profile(base_url)
        return profile.adapt_payload(dict(body), body)

    if client == "anthropic":
        if backend_proto == "openai":
            return anthropic_request_to_chat(body)
        return dict(body)

    raise HTTPException(400, f"unsupported client protocol: {client}")


def convert_upstream_response(
    selection: RouteSelection,
    upstream_data: dict,
    response_id: str | None = None,
) -> dict:
    client = selection.client_protocol
    backend_proto = selection.backend_protocol

    if client == "responses":
        if backend_proto == "anthropic":
            return anthropic_response_to_responses(upstream_data, response_id or uid("resp"))
        return chat_response_to_responses(upstream_data, response_id or uid("resp"))

    if client == "chat":
        if backend_proto == "anthropic":
            return anthropic_response_to_chat(upstream_data)
        return upstream_data

    if client == "anthropic":
        if backend_proto == "openai":
            return chat_response_to_anthropic(upstream_data)
        return upstream_data

    return upstream_data


def client_media_type(client_protocol: str) -> str:
    if client_protocol == "anthropic":
        return "text/event-stream"
    return "text/event-stream"


def _persist_responses(body: dict, response_id: str, request_messages: list, upstream_data: dict, backend_proto: str):
    if not conversation_store.should_store(body):
        return
    if backend_proto == "anthropic":
        assistant = assistant_message_from_anthropic(upstream_data)
    else:
        assistant = assistant_message_from_chat(upstream_data)
    if assistant:
        messages = list(request_messages)
        messages.append(assistant)
        conversation_store.save(response_id, messages, parent_id=body.get("previous_response_id"))


class ProxyHandler:
    def __init__(self, upstream_client: UpstreamClient, selector: Selector | None = None):
        self.upstream = upstream_client
        self.selector = selector or Selector()

    async def handle(self, client_protocol: str, body: dict) -> JSONResponse | StreamingResponse:
        try:
            selection = self.selector.select(client_protocol, body)
        except ModelNotFoundError as exc:
            raise HTTPException(404, {"error": str(exc), "model": exc.model}) from exc
        except CapabilityError as exc:
            raise HTTPException(
                400,
                {
                    "error": str(exc),
                    "model": exc.model,
                    "needs_vision": exc.needs_vision,
                    "estimated_tokens": exc.estimated_tokens,
                },
            ) from exc

        routed_body = dict(body)
        routed_body["model"] = selection.model
        try:
            return await self._dispatch(selection, routed_body)
        finally:
            self.selector.release_busy(selection)

    async def _dispatch(self, selection: RouteSelection, body: dict) -> JSONResponse | StreamingResponse:
        if not selection.api_key:
            raise HTTPException(500, f"no API key for backend {selection.backend.name}")

        upstream_payload = build_upstream_payload(selection, body)
        is_stream = bool(upstream_payload.get("stream", False))
        url = selection.upstream_url()
        response_id = uid("resp") if selection.client_protocol == "responses" else None

        request_messages: list[dict] = []
        if selection.client_protocol == "responses":
            _, request_messages = build_messages(
                body,
                base_url=selection.backend.url,
                protocol=selection.backend.protocol,
            )

        if is_stream:
            return await self._stream(selection, body, response_id, request_messages)

        data = await self._post_with_failover(selection, body, url, upstream_payload)
        if selection.client_protocol == "responses" and response_id:
            _persist_responses(body, response_id, request_messages, data, selection.backend_protocol)
        result = convert_upstream_response(selection, data, response_id)
        return JSONResponse(result)

    async def _post_with_failover(
        self,
        selection: RouteSelection,
        body: dict,
        url: str,
        payload: dict,
    ) -> dict:
        current = selection
        tried_keys: set[str] = set()
        tried_models: set[tuple[str, str]] = set()

        while True:
            backend = current.backend
            key = current.api_key
            tried_keys.add(key)
            tried_models.add((backend.name, current.model))
            headers = auth_headers(backend.protocol, key)
            async with concurrency_limiter.acquire(backend.name, key, backend.max_concurrency):
                resp = await self.upstream.post(url, json=payload, headers=headers)

            if resp.status_code == 200:
                return resp.json()

            err_body = resp.content
            if (
                current.auto_routed
                and is_context_overflow_error(resp.status_code, err_body)
            ):
                try:
                    profile = current.profile
                    if profile is None:
                        raise CapabilityError("missing profile", model="ark-auto")
                    current = self.selector.acquire_auto_route(
                        current.client_protocol,
                        body,
                        profile,
                        requested_model=current.requested_model,
                        exclude=tried_models,
                    )
                    body = dict(body)
                    body["model"] = current.model
                    payload = build_upstream_payload(current, body)
                    url = current.upstream_url()
                    tried_keys.clear()
                    continue
                except CapabilityError:
                    pass

            if resp.status_code in FAILOVER_STATUSES and len(tried_keys) < len(backend.keys):
                next_key = self.selector.failover_key(current, resp.status_code)
                if next_key and next_key not in tried_keys:
                    log.warning(
                        "backend %s key failover after %d, trying next key",
                        backend.name, resp.status_code,
                    )
                    current.api_key = key = next_key
                    continue

            raise HTTPException(resp.status_code, resp.text)

    async def _stream(
        self,
        selection: RouteSelection,
        body: dict,
        response_id: str | None,
        request_messages: list[dict],
    ) -> StreamingResponse:
        handler = self

        def on_complete_responses(output: list[dict], client_protocol: str):
            if response_id and client_protocol == "responses":
                assistant = assistant_message_from_output(output)
                if assistant and conversation_store.should_store(body):
                    messages = list(request_messages)
                    messages.append(assistant)
                    conversation_store.save(response_id, messages, parent_id=body.get("previous_response_id"))

        def _stream_error_chunk(client_protocol: str, status_code: int, message: str) -> str:
            if client_protocol == "responses":
                return (
                    f"event: error\n"
                    f"data: {json.dumps({'type': 'error', 'code': status_code, 'message': message})}\n\n"
                )
            if client_protocol == "anthropic":
                return f"event: error\ndata: {json.dumps({'type': 'error', 'error': {'message': message}})}\n\n"
            return f"data: {json.dumps({'error': {'message': message, 'code': status_code}})}\n\n"

        async def _yield_upstream(
            upstream: httpx.Response,
            current: RouteSelection,
            model: str,
        ) -> AsyncIterator[str]:
            client = current.client_protocol
            backend_proto = current.backend_protocol
            if client == "responses" and backend_proto == "anthropic":
                async for chunk in stream_anthropic_to_responses(
                    upstream,
                    response_id or uid("resp"),
                    model,
                    on_complete=lambda o: on_complete_responses(o, client),
                ):
                    yield chunk
            elif client == "responses":
                async for chunk in stream_chat_to_responses(
                    upstream,
                    response_id or uid("resp"),
                    model,
                    on_complete=lambda o: on_complete_responses(o, client),
                ):
                    yield chunk
            elif client == "chat" and backend_proto == "anthropic":
                async for chunk in stream_anthropic_to_chat(upstream, model):
                    yield chunk
            elif client == "anthropic" and backend_proto == "openai":
                async for chunk in stream_chat_to_anthropic(upstream, model):
                    yield chunk
            else:
                async for line in upstream.aiter_lines():
                    if line:
                        yield line + "\n"

        async def event_generator() -> AsyncIterator[str]:
            current = selection
            tried_keys: set[str] = set()
            tried_models: set[tuple[str, str]] = set()
            stream_body = dict(body)
            try:
                while True:
                    backend = current.backend
                    backend_proto = backend.protocol
                    client = current.client_protocol
                    stream_body["model"] = current.model
                    payload = build_upstream_payload(current, stream_body)
                    url = current.upstream_url()
                    model = payload.get("model", current.model)
                    key = current.api_key
                    tried_keys.add(key)
                    tried_models.add((backend.name, current.model))
                    headers = auth_headers(backend_proto, key)
                    retry = False
                    async with concurrency_limiter.acquire(backend.name, key, backend.max_concurrency):
                        async for upstream in handler.upstream.stream_post(url, json=payload, headers=headers):
                            if upstream.status_code != 200:
                                err = await upstream.aread()
                                log.error("upstream stream error %d: %s", upstream.status_code, err[:300])
                                if (
                                    current.auto_routed
                                    and is_context_overflow_error(upstream.status_code, err)
                                ):
                                    try:
                                        profile = current.profile
                                        if profile is None:
                                            raise CapabilityError("missing profile", model="ark-auto")
                                        current = handler.selector.acquire_auto_route(
                                            client,
                                            stream_body,
                                            profile,
                                            requested_model=current.requested_model,
                                            exclude=tried_models,
                                        )
                                        tried_keys.clear()
                                        retry = True
                                        break
                                    except CapabilityError:
                                        pass
                                if (
                                    upstream.status_code in FAILOVER_STATUSES
                                    and len(tried_keys) < len(backend.keys)
                                ):
                                    next_key = handler.selector.failover_key(current, upstream.status_code)
                                    if next_key and next_key not in tried_keys:
                                        log.warning(
                                            "backend %s stream key failover after %d",
                                            backend.name, upstream.status_code,
                                        )
                                        current.api_key = key = next_key
                                        retry = True
                                        break
                                yield _stream_error_chunk(client, upstream.status_code, err.decode())
                                return

                            async for chunk in _yield_upstream(upstream, current, model):
                                yield chunk
                            return
                    if retry:
                        continue
                    break
            except STREAM_READ_ERRORS as exc:
                log.warning("stream read error: %s", exc)
                if selection.client_protocol == "responses":
                    yield (
                        f"event: response.failed\n"
                        f"data: {json.dumps({'type': 'response.failed', 'response': {'id': response_id, 'status': 'failed', 'error': {'type': 'upstream_error', 'message': str(exc)}}}, ensure_ascii=False)}\n\n"
                    )
                else:
                    yield f"data: {json.dumps({'error': str(exc)})}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
