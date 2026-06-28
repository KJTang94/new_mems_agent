from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LLMConfig:
    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class MEMSAPIConfig:
    base_url: str
    username: str
    password: str
    secret_key: str


@dataclass(frozen=True)
class AgentConfig:
    openapi_path: Path
    memory_db: Path
    uploads_dir: Path
    embedding_cache_db: Path
    embedding_model: str


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig
    mems_api: MEMSAPIConfig
    agent: AgentConfig


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(path: str | Path = "config.json") -> AppConfig:
    root = Path.cwd()
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = root / config_path
    raw = _read_json(config_path)

    llm = raw.get("llm", {})
    mems_api = raw.get("mems_api", {})
    agent = raw.get("agent", {})

    openapi_path = Path(os.getenv("MEMS_AGENT_OPENAPI_PATH", agent.get("openapi_path", "openapi_mems.json")))
    memory_db = Path(os.getenv("MEMS_AGENT_MEMORY_DB", agent.get("memory_db", "agent_memory.sqlite3")))
    uploads_dir = Path(os.getenv("MEMS_AGENT_UPLOADS_DIR", agent.get("uploads_dir", "uploads")))
    embedding_cache_db = Path(os.getenv("MEMS_AGENT_EMBEDDING_CACHE_DB", agent.get("embedding_cache_db", "embedding_cache.sqlite3")))
    embedding_model = os.getenv("MEMS_AGENT_EMBEDDING_MODEL", agent.get("embedding_model", "text-embedding-3-large"))
    if not openapi_path.is_absolute():
        openapi_path = root / openapi_path
    if not memory_db.is_absolute():
        memory_db = root / memory_db
    if not uploads_dir.is_absolute():
        uploads_dir = root / uploads_dir
    if not embedding_cache_db.is_absolute():
        embedding_cache_db = root / embedding_cache_db

    return AppConfig(
        llm=LLMConfig(
            api_key=os.getenv("MEMS_AGENT_LLM_API_KEY", llm.get("api_key", "")),
            base_url=os.getenv("MEMS_AGENT_LLM_BASE_URL", llm.get("base_url", "https://yunwu.ai/v1")),
            model=os.getenv("MEMS_AGENT_LLM_MODEL", llm.get("model", "gpt-5.4")),
        ),
        mems_api=MEMSAPIConfig(
            base_url=os.getenv("MEMS_API_BASE_URL", mems_api.get("base_url", "http://localhost:80/api/v1")).rstrip("/"),
            username=os.getenv("MEMS_API_USERNAME", mems_api.get("username", "admin")),
            password=os.getenv("MEMS_API_PASSWORD", mems_api.get("password", "easy2021")),
            secret_key=os.getenv("MEMS_API_SECRET_KEY", mems_api.get("secret_key", "zju-plcc")),
        ),
        agent=AgentConfig(
            openapi_path=openapi_path,
            memory_db=memory_db,
            uploads_dir=uploads_dir,
            embedding_cache_db=embedding_cache_db,
            embedding_model=embedding_model,
        ),
    )
