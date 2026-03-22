"""Contract tests for the OpenAI-compatible HTTP API.

These tests intentionally define a broader compatibility target than the current
server implements. They are expected to fail against the current implementation,
until the API is brought closer to OpenAI compatibility.

Default target:
    http://127.0.0.1:8000

Optional env vars:
    FLASH_MOE_BASE_URL      Base URL for a running server.
    FLASH_MOE_MODEL_ID      Expected model id. Default: qwen3.5-397b-a17b
    FLASH_MOE_SERVER_CMD    Optional command to launch the server for the test run.
    FLASH_MOE_STARTUP_TIMEOUT  Seconds to wait for /health. Default: 180

Run:
    python3 -m unittest -v tests.test_openai_api_contract
"""

from __future__ import annotations

import http.client
import json
import os
import subprocess
import time
import unittest
from typing import Dict, List, Tuple
from urllib.parse import urlparse


class OpenAIAPIContractTests(unittest.TestCase):
    server_proc: subprocess.Popen | None = None
    base_url: str = ""
    model_id: str = ""

    @classmethod
    def setUpClass(cls) -> None:
        cls.base_url = os.environ.get("FLASH_MOE_BASE_URL", "http://127.0.0.1:8000")
        cls.model_id = os.environ.get("FLASH_MOE_MODEL_ID", "qwen3.5-397b-a17b")
        startup_timeout = float(os.environ.get("FLASH_MOE_STARTUP_TIMEOUT", "180"))

        server_cmd = os.environ.get("FLASH_MOE_SERVER_CMD")
        if server_cmd:
            cls.server_proc = subprocess.Popen(
                server_cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )

        if not cls._wait_for_health(startup_timeout):
            if cls.server_proc:
                captured = ""
                if cls.server_proc.stdout:
                    try:
                        captured = cls.server_proc.stdout.read()
                    except Exception:
                        captured = ""
                raise AssertionError(
                    "Flash-MoE server failed to become healthy within the timeout.\n"
                    f"Command: {server_cmd}\n"
                    f"Output:\n{captured}"
                )
            raise unittest.SkipTest(
                "Flash-MoE server is not running. Set FLASH_MOE_SERVER_CMD to launch it "
                "or start the server manually before running these contract tests."
            )

    @classmethod
    def tearDownClass(cls) -> None:
        if cls.server_proc is not None:
            cls.server_proc.terminate()
            try:
                cls.server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                cls.server_proc.kill()
                cls.server_proc.wait(timeout=10)
            cls.server_proc = None

    @classmethod
    def _wait_for_health(cls, timeout_s: float) -> bool:
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                status, _headers, body = cls._request("GET", "/health")
                if status == 200:
                    payload = json.loads(body.decode("utf-8"))
                    if payload.get("status") == "ok":
                        return True
            except Exception:
                pass
            time.sleep(1.0)
        return False

    @classmethod
    def _connection(cls) -> http.client.HTTPConnection:
        parsed = urlparse(cls.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if parsed.scheme == "https":
            return http.client.HTTPSConnection(host, port, timeout=60)
        return http.client.HTTPConnection(host, port, timeout=60)

    @classmethod
    def _base_path(cls) -> str:
        parsed = urlparse(cls.base_url)
        path = parsed.path or ""
        return path.rstrip("/")

    @classmethod
    def _request(
        cls,
        method: str,
        path: str,
        body: bytes | None = None,
        headers: Dict[str, str] | None = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = cls._connection()
        try:
            full_path = f"{cls._base_path()}{path}"
            conn.request(method, full_path, body=body, headers=headers or {})
            resp = conn.getresponse()
            payload = resp.read()
            header_map = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, header_map, payload
        finally:
            conn.close()

    @classmethod
    def _request_json(cls, method: str, path: str, payload: dict) -> Tuple[int, Dict[str, str], bytes]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer test-key",
        }
        return cls._request(method, path, body=body, headers=headers)

    @classmethod
    def _stream_request_json(cls, path: str, payload: dict):
        conn = cls._connection()
        full_path = f"{cls._base_path()}{path}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": "Bearer test-key",
        }
        conn.request("POST", full_path, body=body, headers=headers)
        resp = conn.getresponse()
        return conn, resp

    def _chat_payload(self, **overrides) -> dict:
        payload = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "Reply with the exact string OK."},
            ],
            "max_tokens": 8,
            "stream": False,
        }
        payload.update(overrides)
        return payload

    def test_health_endpoint_returns_status_ok(self) -> None:
        status, headers, body = self._request("GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("application/json"))
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertIn("model", payload)

    def test_models_list_matches_openai_shape(self) -> None:
        status, headers, body = self._request("GET", "/v1/models")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("application/json"))

        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["object"], "list")
        self.assertIsInstance(payload["data"], list)
        self.assertGreater(len(payload["data"]), 0)

        model = payload["data"][0]
        self.assertEqual(model["object"], "model")
        self.assertIn("id", model)
        self.assertIn("created", model)
        self.assertIsInstance(model["created"], int)
        self.assertIn("owned_by", model)

    def test_model_detail_endpoint_exists(self) -> None:
        status, headers, body = self._request("GET", f"/v1/models/{self.model_id}")
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("application/json"))

        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["object"], "model")
        self.assertEqual(payload["id"], self.model_id)
        self.assertIn("created", payload)
        self.assertIn("owned_by", payload)

    def test_chat_completions_non_stream_returns_openai_json_response(self) -> None:
        status, headers, body = self._request_json(
            "POST",
            "/v1/chat/completions",
            self._chat_payload(stream=False),
        )
        self.assertEqual(status, 200)
        self.assertTrue(
            headers.get("content-type", "").startswith("application/json"),
            msg=f"expected application/json, got {headers.get('content-type')}",
        )

        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["object"], "chat.completion")
        self.assertIn("id", payload)
        self.assertIn("created", payload)
        self.assertEqual(payload["model"], self.model_id)
        self.assertIn("choices", payload)
        self.assertEqual(len(payload["choices"]), 1)
        choice = payload["choices"][0]
        self.assertEqual(choice["index"], 0)
        self.assertIn("message", choice)
        self.assertEqual(choice["message"]["role"], "assistant")
        self.assertIn("content", choice["message"])
        self.assertIn("finish_reason", choice)
        self.assertIn("usage", payload)
        self.assertIn("prompt_tokens", payload["usage"])
        self.assertIn("completion_tokens", payload["usage"])
        self.assertIn("total_tokens", payload["usage"])

    def test_chat_completions_rejects_unknown_model(self) -> None:
        status, headers, body = self._request_json(
            "POST",
            "/v1/chat/completions",
            self._chat_payload(model="definitely-not-a-real-model", stream=False),
        )
        self.assertIn(status, (400, 404))
        self.assertTrue(headers.get("content-type", "").startswith("application/json"))

        payload = json.loads(body.decode("utf-8"))
        self.assertIn("error", payload)
        self.assertIsInstance(payload["error"], dict)
        self.assertIn("message", payload["error"])
        self.assertIn("type", payload["error"])

    def test_chat_completions_stream_returns_openai_chunk_schema(self) -> None:
        conn, resp = self._stream_request_json(
            "/v1/chat/completions",
            self._chat_payload(stream=True),
        )
        try:
            self.assertEqual(resp.status, 200)
            content_type = dict((k.lower(), v) for k, v in resp.getheaders()).get("content-type", "")
            self.assertTrue(
                content_type.startswith("text/event-stream"),
                msg=f"expected text/event-stream, got {content_type}",
            )

            chunks: List[dict] = []
            saw_done = False
            for _ in range(256):
                raw = resp.fp.readline()
                if not raw:
                    break
                line = raw.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    saw_done = True
                    break
                chunks.append(json.loads(data))

            self.assertTrue(chunks, "expected at least one SSE data chunk")
            first = chunks[0]
            self.assertEqual(first["object"], "chat.completion.chunk")
            self.assertIn("id", first)
            self.assertIn("created", first)
            self.assertEqual(first["model"], self.model_id)
            self.assertIn("choices", first)
            self.assertEqual(first["choices"][0]["index"], 0)
            self.assertIn("delta", first["choices"][0])
            self.assertTrue(
                "role" in first["choices"][0]["delta"] or "content" in first["choices"][0]["delta"],
                "stream chunks should contain assistant role or content deltas",
            )
            self.assertTrue(saw_done, "expected terminating [DONE] SSE event")
            self.assertTrue(
                any(chunk["choices"][0].get("finish_reason") == "stop" for chunk in chunks),
                "expected a final chunk with finish_reason='stop'",
            )
        finally:
            conn.close()

    def test_legacy_completions_endpoint_exists(self) -> None:
        payload = {
            "model": self.model_id,
            "prompt": "Reply with OK.",
            "max_tokens": 8,
            "stream": False,
        }
        status, headers, body = self._request_json("POST", "/v1/completions", payload)
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("content-type", "").startswith("application/json"))

        response = json.loads(body.decode("utf-8"))
        self.assertEqual(response["object"], "text_completion")
        self.assertIn("id", response)
        self.assertIn("created", response)
        self.assertEqual(response["model"], self.model_id)
        self.assertEqual(len(response["choices"]), 1)
        self.assertIn("text", response["choices"][0])
        self.assertIn("finish_reason", response["choices"][0])
        self.assertIn("usage", response)


if __name__ == "__main__":
    unittest.main()
