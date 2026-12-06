"""A small client for the three Ollama calls the service makes."""
from __future__ import annotations

from dataclasses import dataclass, field

import httpx

from .errors import ModelNotFound, OllamaError, OllamaTimeout, OllamaUnavailable, ToolsUnsupported


@dataclass
class ToolCall:
    name: str
    arguments: dict


@dataclass
class ChatReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        llm_model: str,
        embed_model: str,
        llm_timeout_s: float = 120,
        embed_timeout_s: float = 30,
        transport: httpx.BaseTransport | None = None,
    ):
        self.llm_model = llm_model
        self.embed_model = embed_model
        self._llm_timeout = llm_timeout_s
        self._embed_timeout = embed_timeout_s
        self._http = httpx.Client(base_url=base_url.rstrip("/"), transport=transport)

    # -- plumbing -----------------------------------------------------------
    def _request(self, method: str, path: str, timeout: float, **kwargs) -> dict:
        try:
            response = self._http.request(method, path, timeout=timeout, **kwargs)
        except httpx.TimeoutException as exc:
            raise OllamaTimeout(f"Ollama did not answer {path} within {timeout:g} s") from exc
        except httpx.TransportError as exc:
            raise OllamaUnavailable(f"Ollama is not reachable at {self._http.base_url}") from exc
        if response.status_code >= 400:
            try:
                detail = str(response.json().get("error", ""))
            except ValueError:
                detail = response.text[:200]
            if "does not support tools" in detail:
                raise ToolsUnsupported(detail)
            if response.status_code == 404 or "not found" in detail:
                raise ModelNotFound(detail or f"model not found ({path})")
            raise OllamaError(f"Ollama returned {response.status_code} for {path}: {detail}")
        try:
            return response.json()
        except ValueError as exc:
            raise OllamaError(f"Ollama sent a reply that is not JSON for {path}") from exc

    # -- calls --------------------------------------------------------------
    def models(self) -> list[str]:
        """Names of the pulled models, e.g. 'bge-m3:latest'."""
        data = self._request("GET", "/api/tags", timeout=10)
        return [m.get("name", "") for m in data.get("models", [])]

    def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        json_mode: bool = False,
        temperature: float = 0.0,
    ) -> ChatReply:
        body: dict = {
            "model": self.llm_model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            body["tools"] = tools
        if json_mode:
            body["format"] = "json"
        data = self._request("POST", "/api/chat", timeout=self._llm_timeout, json=body)
        message = data.get("message") or {}
        calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            calls.append(ToolCall(name=str(fn.get("name", "")), arguments=args if isinstance(args, dict) else {}))
        return ChatReply(content=str(message.get("content") or ""), tool_calls=calls)

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        data = self._request(
            "POST", "/api/embed", timeout=self._embed_timeout, json={"model": self.embed_model, "input": texts}
        )
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise OllamaError("Ollama returned a different number of embeddings than texts")
        return vectors


def has_model(pulled: list[str], wanted: str) -> bool:
    """'bge-m3' matches 'bge-m3:latest'; a name with a tag must match exactly."""
    if ":" in wanted:
        return wanted in pulled
    return any(name == wanted or name.split(":")[0] == wanted for name in pulled)
