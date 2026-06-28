from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any

from openai import OpenAI

from .config import LLMConfig
from .models import APIEndpoint, Attachment
from .openapi_loader import OpenAPILoader


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-large"


class EmbeddingRetriever:
    def __init__(self, config: LLMConfig, openapi: OpenAPILoader, cache_path: Path, model: str = DEFAULT_EMBEDDING_MODEL):
        self.config = config
        self.openapi = openapi
        self.cache_path = cache_path
        self.model = model
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=30.0, max_retries=1)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def retrieve(self, query: str, attachments: list[Attachment] | None = None, limit: int = 20) -> list[APIEndpoint]:
        endpoints = self.openapi.endpoints()
        if not endpoints:
            return []
        try:
            self._ensure_index(endpoints)
            query_vector = self._embed_texts([self._query_text(query, attachments or [])])[0]
            endpoint_by_id = {endpoint.operation_id: endpoint for endpoint in endpoints}
            semantic_scored: list[tuple[float, APIEndpoint]] = []
            for operation_id, vector in self._load_vectors().items():
                endpoint = endpoint_by_id.get(operation_id)
                if endpoint:
                    semantic_scored.append((cosine_similarity(query_vector, vector), endpoint))
            semantic_scored.sort(key=lambda item: item[0], reverse=True)

            pool: dict[str, tuple[float, APIEndpoint]] = {}
            for semantic, endpoint in semantic_scored[: max(limit * 4, 50)]:
                pool[endpoint.operation_id] = (semantic, endpoint)
            for endpoint in self.openapi.top_candidates(query, limit=max(limit * 2, 30)):
                pool.setdefault(endpoint.operation_id, (0.0, endpoint))

            reranked: list[tuple[float, APIEndpoint]] = []
            for semantic, endpoint in pool.values():
                lexical = self.openapi.keyword_score(query, endpoint)
                reranked.append((semantic * 80.0 + min(lexical, 80.0) * 5.0, endpoint))
            reranked.sort(key=lambda item: item[0], reverse=True)
            return [endpoint for _, endpoint in reranked[:limit]]
        except Exception:
            return self.openapi.top_candidates(query, limit=limit)

    def _ensure_index(self, endpoints: list[APIEndpoint]) -> None:
        spec_mtime = self.openapi.spec_mtime()
        docs = [(endpoint.operation_id, self._endpoint_doc(endpoint)) for endpoint in endpoints]
        doc_hash = hashlib.sha256(json.dumps(docs, ensure_ascii=False).encode("utf-8")).hexdigest()
        meta = self._get_meta()
        if meta.get("spec_mtime") == str(spec_mtime) and meta.get("model") == self.model and meta.get("doc_hash") == doc_hash:
            return

        vectors: dict[str, list[float]] = {}
        batch_size = 64
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            embeddings = self._embed_texts([doc for _, doc in batch])
            for (operation_id, _), vector in zip(batch, embeddings):
                vectors[operation_id] = vector

        with sqlite3.connect(self.cache_path) as conn:
            conn.execute("delete from endpoint_embeddings")
            conn.executemany(
                "insert into endpoint_embeddings(operation_id, vector_json, updated_at) values (?, ?, ?)",
                [(operation_id, json.dumps(vector), time.time()) for operation_id, vector in vectors.items()],
            )
            conn.execute("delete from meta")
            conn.executemany(
                "insert into meta(key, value) values (?, ?)",
                [("spec_mtime", str(spec_mtime)), ("model", self.model), ("doc_hash", doc_hash)],
            )

    def _endpoint_doc(self, endpoint: APIEndpoint) -> str:
        body = endpoint.request_body
        parts = [
            f"operation_id: {endpoint.operation_id}",
            f"method: {endpoint.method}",
            f"path: {endpoint.path}",
            f"summary: {endpoint.summary}",
            f"description: {endpoint.description}",
            f"tags: {' '.join(endpoint.tags)}",
        ]
        if endpoint.parameters:
            parts.append("parameters: " + "; ".join(f"{p.name} {p.location} {p.description}" for p in endpoint.parameters))
        if body:
            parts.extend(
                [
                    f"request content type: {body.content_type or ''}",
                    f"request description: {body.description}",
                    f"request schema summary: {_schema_summary(body.schema)}",
                ]
            )
        return "\n".join(part for part in parts if part.strip())

    def _query_text(self, query: str, attachments: list[Attachment]) -> str:
        if not attachments:
            return query
        attachment_text = " ".join(f"附件 文件名 {a.filename} 类型 {a.content_type}" for a in attachments)
        return f"{query}\n{attachment_text}"

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(model=self.model, input=texts)
        return [item.embedding for item in response.data]

    def _load_vectors(self) -> dict[str, list[float]]:
        with sqlite3.connect(self.cache_path) as conn:
            rows = conn.execute("select operation_id, vector_json from endpoint_embeddings").fetchall()
        return {operation_id: json.loads(vector_json) for operation_id, vector_json in rows}

    def _get_meta(self) -> dict[str, str]:
        with sqlite3.connect(self.cache_path) as conn:
            rows = conn.execute("select key, value from meta").fetchall()
        return dict(rows)

    def _init_db(self) -> None:
        with sqlite3.connect(self.cache_path) as conn:
            conn.execute("create table if not exists meta(key text primary key, value text not null)")
            conn.execute(
                """
                create table if not exists endpoint_embeddings(
                    operation_id text primary key,
                    vector_json text not null,
                    updated_at real not null
                )
                """
            )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


def _schema_summary(schema: dict[str, Any] | None, depth: int = 0) -> str:
    if not isinstance(schema, dict) or depth > 2:
        return ""
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = "/".join(str(item) for item in schema_type)
    bits = [str(schema_type or "object")]
    if "description" in schema:
        bits.append(str(schema["description"]))
    if "enum" in schema:
        bits.append("enum " + ",".join(str(item) for item in schema["enum"]))
    if "properties" in schema:
        props = []
        for name, prop_schema in (schema.get("properties") or {}).items():
            prop_type = prop_schema.get("type") if isinstance(prop_schema, dict) else ""
            if isinstance(prop_type, list):
                prop_type = "/".join(str(item) for item in prop_type)
            props.append(f"{name}:{prop_type} {_schema_summary(prop_schema, depth + 1)}")
        bits.append("properties " + "; ".join(props))
    if "items" in schema and isinstance(schema["items"], dict):
        bits.append("items " + _schema_summary(schema["items"], depth + 1))
    if "prefixItems" in schema:
        bits.append("prefixItems " + "; ".join(_schema_summary(item, depth + 1) for item in schema["prefixItems"] if isinstance(item, dict)))
    return " ".join(bit for bit in bits if bit)
