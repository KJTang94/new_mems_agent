from __future__ import annotations

import json
import mimetypes
import uuid
import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Any

from aiohttp import web

from mems_agent.agent import MEMSAgent
from mems_agent.config import load_config
from mems_agent.models import Attachment


ROOT = Path(__file__).parent.resolve()


def create_app() -> web.Application:
    config = load_config()
    config.agent.uploads_dir.mkdir(parents=True, exist_ok=True)
    agent = MEMSAgent(config)
    app = web.Application(client_max_size=128 * 1024**2)
    app["agent"] = agent
    app["uploads_dir"] = config.agent.uploads_dir
    app.router.add_get("/", index)
    app.router.add_static("/static", ROOT / "web_static")
    app.router.add_post("/api/chat", chat)
    app.router.add_post("/api/chat/stream", chat_stream)
    app.router.add_post("/api/confirm", confirm)
    app.router.add_post("/api/confirm/stream", confirm_stream)
    app.router.add_get("/api/health", health)
    return app


async def index(request: web.Request) -> web.Response:
    return web.FileResponse(ROOT / "web_static" / "index.html")


async def health(request: web.Request) -> web.Response:
    return web.json_response(request.app["agent"].service_health(), dumps=json_dumps)


async def chat(request: web.Request) -> web.Response:
    data = await request.post()
    session_id = str(data.get("session_id") or "web")
    message = str(data.get("message") or "")
    attachments = await save_uploads(request.app["uploads_dir"], data)
    response = request.app["agent"].chat(session_id, message, attachments)
    return web.json_response(serialize_response(response), dumps=json_dumps)


async def chat_stream(request: web.Request) -> web.StreamResponse:
    data = await request.post()
    session_id = str(data.get("session_id") or "web")
    message = str(data.get("message") or "")
    attachments = await save_uploads(request.app["uploads_dir"], data)
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def progress(event: str, payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"event": event, "payload": payload})

    async def run_agent() -> None:
        try:
            await asyncio.to_thread(request.app["agent"].chat, session_id, message, attachments, progress)
        except Exception as exc:
            await queue.put({"event": "error", "payload": {"message": str(exc)}})
        finally:
            await queue.put(None)

    asyncio.create_task(run_agent())
    return await stream_events(request, queue)


async def confirm(request: web.Request) -> web.Response:
    payload = await request.json()
    session_id = str(payload.get("session_id") or "web")
    clarification_id = str(payload.get("clarification_id") or "")
    values = payload.get("values") or {}
    response = request.app["agent"].confirm(session_id, clarification_id, values)
    return web.json_response(serialize_response(response), dumps=json_dumps)


async def confirm_stream(request: web.Request) -> web.StreamResponse:
    payload = await request.json()
    session_id = str(payload.get("session_id") or "web")
    clarification_id = str(payload.get("clarification_id") or "")
    values = payload.get("values") or {}
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def progress(event: str, event_payload: dict[str, Any]) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, {"event": event, "payload": event_payload})

    async def run_agent() -> None:
        try:
            await asyncio.to_thread(request.app["agent"].confirm, session_id, clarification_id, values, progress)
        except Exception as exc:
            await queue.put({"event": "error", "payload": {"message": str(exc)}})
        finally:
            await queue.put(None)

    asyncio.create_task(run_agent())
    return await stream_events(request, queue)


async def stream_events(request: web.Request, queue: asyncio.Queue[dict[str, Any] | None]) -> web.StreamResponse:
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
    await response.prepare(request)
    while True:
        item = await queue.get()
        if item is None:
            await response.write(b"event: done\ndata: {}\n\n")
            break
        await response.write(f"event: {item['event']}\n".encode("utf-8"))
        await response.write(f"data: {json_dumps(item['payload'])}\n\n".encode("utf-8"))
    await response.write_eof()
    return response


async def save_uploads(uploads_dir: Path, data: Any) -> list[Attachment]:
    attachments: list[Attachment] = []
    for key, value in data.items():
        if not hasattr(value, "filename") or not value.filename:
            continue
        file_id = uuid.uuid4().hex
        target = uploads_dir / f"{file_id}_{Path(value.filename).name}"
        with target.open("wb") as fh:
            while True:
                chunk = value.file.read(1024 * 1024)
                if not chunk:
                    break
                fh.write(chunk)
        attachments.append(
            Attachment(
                id=file_id,
                filename=value.filename,
                path=target,
                content_type=value.content_type or mimetypes.guess_type(value.filename)[0] or "application/octet-stream",
            )
        )
    return attachments


def serialize_response(response) -> dict[str, Any]:
    return asdict(response)


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


if __name__ == "__main__":
    web.run_app(create_app(), host="127.0.0.1", port=8088)
