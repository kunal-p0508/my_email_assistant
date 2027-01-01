"""A small client for model inference against an Ollama server."""
import json
import os
from typing import Iterator, TypeVar

import httpx
from pydantic import BaseModel

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class OllamaError(RuntimeError):
    """Any failure talking to Ollama."""


class OllamaClient:
    """Chat, streaming, structured output and embeddings over Ollama's REST API.

    Usage:
        with OllamaClient(model="qwen3:8b") as llm:
            print(llm.generate("Why is the sky blue?"))
    """

    def __init__(
        self,
        model: str = "qwen3:8b",
        embed_model: str = "nomic-embed-text",
        host: str | None = None,
        timeout: float = 300.0,  # loading a large model can take minutes
        options: dict | None = None,  # e.g. {"temperature": 0, "num_ctx": 8192}
    ):
        self.model = model
        self.embed_model = embed_model
        self.options = options or {}
        self._http = httpx.Client(
            base_url=host or os.getenv("OLLAMA_URL", "http://localhost:11434"),
            timeout=httpx.Timeout(timeout, connect=5.0),
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self._http.close()

    # ---- inference ----
    def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        tools: list[dict] | None = None,
        format: str | dict | None = None,
        think: bool | None = None,
        options: dict | None = None,
    ) -> dict:
        """Return the assistant message: {"role", "content", and maybe "thinking" / "tool_calls"}."""
        payload = self._chat_payload(messages, model, tools, format, think, options, stream=False)
        return self._request("POST", "/api/chat", json=payload)["message"]

    def generate(self, prompt: str, *, system: str | None = None, **kwargs) -> str:
        """One prompt in, text out."""
        return self.chat(self._messages(prompt, system), **kwargs)["content"]

    def stream(
        self,
        prompt: str,
        *,
        system: str | None = None,
        model: str | None = None,
        think: bool | None = None,
        options: dict | None = None,
    ) -> Iterator[str]:
        """Yield text chunks as the model produces them."""
        payload = self._chat_payload(
            self._messages(prompt, system), model, None, None, think, options, stream=True
        )
        try:
            with self._http.stream("POST", "/api/chat", json=payload) as response:
                if response.is_error:
                    response.read()  # a streamed body must be read before we can inspect it
                self._check_response(response)
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:  # failures mid-stream arrive with status 200
                        raise OllamaError(chunk["error"])
                    if text := chunk.get("message", {}).get("content"):
                        yield text
        except httpx.RequestError as e:
            raise OllamaError(f"Request to {self._http.base_url} failed: {e!r}") from e

    def structured(
        self, prompt: str, schema: type[SchemaT], *, system: str | None = None, **kwargs
    ) -> SchemaT:
        """Return a validated instance of a Pydantic model."""
        content = self.generate(prompt, system=system, format=schema.model_json_schema(), **kwargs)
        return schema.model_validate_json(content)

    def embed(self, texts: str | list[str], *, model: str | None = None) -> list[list[float]]:
        """Return one vector per input text."""
        payload = {"model": model or self.embed_model, "input": texts}
        return self._request("POST", "/api/embed", json=payload)["embeddings"]

    def list_models(self) -> list[str]:
        return [m["name"] for m in self._request("GET", "/api/tags")["models"]]

    # ---- internals ----
    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict]:
        messages = [{"role": "system", "content": system}] if system else []
        return messages + [{"role": "user", "content": prompt}]

    def _chat_payload(self, messages, model, tools, format, think, options, *, stream) -> dict:
        payload = {
            "model": model or self.model,
            "messages": messages,
            "stream": stream,
            "options": {**self.options, **(options or {})},  # per-call values win
        }
        optional = {"tools": tools, "format": format, "think": think}
        payload.update({k: v for k, v in optional.items() if v is not None})
        return payload

    def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.RequestError as e:
            raise OllamaError(f"Request to {self._http.base_url} failed: {e!r}") from e
        self._check_response(response)
        return response.json()

    def _check_response(self, response: httpx.Response) -> None:
        """Raise OllamaError if Ollama rejected the request."""
        # Possible improvement: map status codes (404, 400) to messages that say how to fix them.
        if response.is_error:
            raise OllamaError(f"Ollama returned {response.status_code}: {response.text}")
