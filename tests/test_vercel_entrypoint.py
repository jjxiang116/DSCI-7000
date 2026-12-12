import asyncio
import json
import unittest

from app import app


async def asgi_get(path: str) -> tuple[int, dict[str, str]]:
    sent = []
    request_sent = False

    async def receive():
        nonlocal request_sent
        if request_sent:
            return {"type": "http.disconnect"}
        request_sent = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "headers": [(b"host", b"test")],
            "server": ("test", 80),
            "client": ("test", 1),
            "root_path": "",
        },
        receive,
        send,
    )
    response = next(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return response["status"], json.loads(body)


class VercelEntrypointTests(unittest.TestCase):
    def test_root_describes_service(self):
        status, payload = asyncio.run(asgi_get("/"))
        self.assertEqual(status, 200)
        self.assertEqual(payload, {
            "service": "team15-taxi-demand",
            "status": "ready",
            "health": "/health",
        })

    def test_health_endpoint(self):
        status, payload = asyncio.run(asgi_get("/health"))
        self.assertEqual(status, 200)
        self.assertEqual(payload, {"status": "ok"})
