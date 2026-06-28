from __future__ import annotations

import json
import re
from dataclasses import asdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .models import APIEndpoint, APIParameter, RequestBodySpec


HTTP_METHODS = {"get", "post", "put", "patch", "delete"}


class OpenAPILoader:
    def __init__(self, path: Path):
        self.path = path
        self._mtime: float | None = None
        self._raw: dict[str, Any] = {}
        self._endpoints: list[APIEndpoint] = []
        self._by_operation: dict[str, APIEndpoint] = {}

    def spec_mtime(self) -> float:
        return self.path.stat().st_mtime

    def endpoints(self) -> list[APIEndpoint]:
        self._refresh_if_needed()
        return self._endpoints

    def get(self, operation_id: str) -> APIEndpoint | None:
        self._refresh_if_needed()
        return self._by_operation.get(operation_id)

    def top_candidates(self, query: str, limit: int = 12) -> list[APIEndpoint]:
        self._refresh_if_needed()
        scored = [(self.keyword_score(query, ep), ep) for ep in self._endpoints]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [ep for score, ep in scored[:limit] if score > 0]

    def keyword_score(self, query: str, endpoint: APIEndpoint) -> float:
        query_l = query.lower()
        text = endpoint_search_text(endpoint).lower()
        score = 0.0
        summary_l = endpoint.summary.lower()
        path_l = endpoint.path.lower()
        operation_l = endpoint.operation_id.lower()
        compact_query = re.sub(r"\s+", "", query_l)
        compact_text = re.sub(r"\s+", "", text)
        if compact_query and compact_query in compact_text:
            score += 12.0
        if compact_query and compact_query in re.sub(r"\s+", "", summary_l):
            score += 30.0
        for token in _query_tokens(query_l):
            if token and token in text:
                score += 3.0 if len(token) > 1 else 0.5
            if token and token in summary_l:
                score += 6.0 if len(token) > 1 else 1.0
        score += SequenceMatcher(None, query_l, text[: max(120, len(query_l) * 3)]).ratio()
        for word in re.findall(r"[a-zA-Z_]{3,}", query_l):
            if word in operation_l or word in path_l:
                score += 2.0
        if "开始" in query and ("开始" in text or "startflow" in text or "startflows" in text):
            score += 35.0
        if "报表" in query and ("报表" in text or "flow" in path_l or "flows" in path_l):
            score += 12.0
        if "简洁模式" in query and "简洁模式" in text:
            score += 45.0
        return score

    def to_llm_tool_doc(self, endpoint: APIEndpoint) -> dict[str, Any]:
        return {
            "operation_id": endpoint.operation_id,
            "method": endpoint.method,
            "path": endpoint.path,
            "summary": endpoint.summary,
            "description": endpoint.description,
            "tags": endpoint.tags,
            "parameters": [asdict(p) for p in endpoint.parameters if not self.is_auth_header(p)],
            "request_body": asdict(endpoint.request_body) if endpoint.request_body else None,
        }

    @staticmethod
    def is_auth_header(param: APIParameter) -> bool:
        return param.location == "header" and param.name.lower() in {"access-token", "authorization"}

    def resolve_schema(self, schema: dict[str, Any] | None, depth: int = 0) -> dict[str, Any]:
        if not schema or depth > 8:
            return schema or {}
        if "$ref" in schema:
            ref = schema["$ref"]
            if ref.startswith("#/"):
                node: Any = self._raw
                for part in ref[2:].split("/"):
                    node = node.get(part, {})
                resolved = self.resolve_schema(node, depth + 1)
                merged = {k: v for k, v in schema.items() if k != "$ref"}
                return {**resolved, **merged}
        result: dict[str, Any] = {}
        for key, value in schema.items():
            if isinstance(value, dict):
                result[key] = self.resolve_schema(value, depth + 1)
            elif isinstance(value, list):
                result[key] = [self.resolve_schema(v, depth + 1) if isinstance(v, dict) else v for v in value]
            else:
                result[key] = value
        return result

    def _refresh_if_needed(self) -> None:
        mtime = self.path.stat().st_mtime
        if self._mtime == mtime:
            return
        self._raw = json.loads(self.path.read_text(encoding="utf-8"))
        raw_operations: list[tuple[str, str, dict[str, Any]]] = []
        for path, path_item in self._raw.get("paths", {}).items():
            for method, operation in path_item.items():
                if method.lower() not in HTTP_METHODS:
                    continue
                raw_operations.append((path, method, operation))
        operation_counts: dict[str, int] = {}
        for path, method, operation in raw_operations:
            operation_id = operation.get("operationId") or f"{method}_{path}".replace("/", "_").replace("{", "").replace("}", "")
            operation_counts[operation_id] = operation_counts.get(operation_id, 0) + 1

        endpoints: list[APIEndpoint] = []
        for path, method, operation in raw_operations:
                parameters = [
                    APIParameter(
                        name=p.get("name", ""),
                        location=p.get("in", ""),
                        required=bool(p.get("required", False)),
                        schema=self.resolve_schema(p.get("schema", {})),
                        description=p.get("description", ""),
                    )
                    for p in operation.get("parameters", []) or []
                ]
                request_body = self._parse_request_body(operation.get("requestBody"))
                base_operation_id = operation.get("operationId") or f"{method}_{path}".replace("/", "_").replace("{", "").replace("}", "")
                operation_id = base_operation_id
                if operation_counts.get(base_operation_id, 0) > 1:
                    operation_id = f"{base_operation_id}__{method.lower()}__{_safe_path_id(path)}"
                endpoints.append(
                    APIEndpoint(
                        method=method.upper(),
                        path=path,
                        operation_id=operation_id,
                        summary=operation.get("summary", ""),
                        description=operation.get("description", ""),
                        tags=list(operation.get("tags", []) or []),
                        parameters=parameters,
                        request_body=request_body,
                    )
                )
        self._endpoints = endpoints
        self._by_operation = {ep.operation_id: ep for ep in endpoints}
        self._mtime = mtime

    def _parse_request_body(self, body: dict[str, Any] | None) -> RequestBodySpec | None:
        if not body:
            return None
        content = body.get("content", {}) or {}
        content_type = None
        schema: dict[str, Any] = {}
        for preferred in ("application/json", "multipart/form-data", "application/octet-stream", "text/plain"):
            if preferred in content:
                content_type = preferred
                schema = content[preferred].get("schema", {}) or {}
                break
        if content_type is None and content:
            content_type = next(iter(content.keys()))
            schema = content[content_type].get("schema", {}) or {}
        return RequestBodySpec(
            required=bool(body.get("required", False)),
            content_type=content_type,
            schema=self.resolve_schema(schema),
            description=body.get("description", ""),
        )


def endpoint_search_text(endpoint: APIEndpoint) -> str:
    return " ".join(
        [
            endpoint.operation_id,
            endpoint.method,
            endpoint.path,
            endpoint.summary,
            endpoint.description,
            " ".join(endpoint.tags),
            " ".join(f"{p.name} {p.location} {p.description} {json.dumps(p.schema, ensure_ascii=False)}" for p in endpoint.parameters),
            _request_body_text(endpoint.request_body),
        ]
    )


def _request_body_text(request_body: RequestBodySpec | None) -> str:
    if not request_body:
        return ""
    return " ".join(
        [
            request_body.content_type or "",
            request_body.description,
            json.dumps(request_body.schema, ensure_ascii=False),
        ]
    )


def _query_tokens(text: str) -> list[str]:
    ascii_tokens = re.findall(r"[a-zA-Z0-9_]+", text)
    cjk_sequences = _cjk_sequences(text)
    cjk_tokens: list[str] = []
    for sequence in cjk_sequences:
        cjk_tokens.append(sequence)
        cjk_tokens.extend(sequence[i : i + 2] for i in range(max(0, len(sequence) - 1)))
        cjk_tokens.extend(sequence[i : i + 3] for i in range(max(0, len(sequence) - 2)))
    return ascii_tokens + cjk_tokens


def _cjk_sequences(text: str) -> list[str]:
    sequences: list[str] = []
    current: list[str] = []
    for char in text:
        if 0x4E00 <= ord(char) <= 0x9FFF:
            current.append(char)
        elif current:
            sequences.append("".join(current))
            current = []
    if current:
        sequences.append("".join(current))
    return sequences


def _safe_path_id(path: str) -> str:
    cleaned = path.strip("/").replace("{", "").replace("}", "")
    return re.sub(r"[^a-zA-Z0-9]+", "_", cleaned).strip("_")
