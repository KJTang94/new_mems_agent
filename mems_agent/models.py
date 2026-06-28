from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal


HTTPMethod = Literal["GET", "POST", "PUT", "PATCH", "DELETE"]


@dataclass
class APIParameter:
    name: str
    location: str
    required: bool
    schema: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class RequestBodySpec:
    required: bool
    content_type: str | None
    schema: dict[str, Any] = field(default_factory=dict)
    description: str = ""


@dataclass
class APIEndpoint:
    method: HTTPMethod
    path: str
    operation_id: str
    summary: str = ""
    description: str = ""
    tags: list[str] = field(default_factory=list)
    parameters: list[APIParameter] = field(default_factory=list)
    request_body: RequestBodySpec | None = None


@dataclass
class Attachment:
    id: str
    filename: str
    path: Path
    content_type: str = "application/octet-stream"


@dataclass
class PlannedStep:
    operation_id: str
    method: str
    path: str
    summary: str
    rationale: str = ""
    path_params: dict[str, Any] = field(default_factory=dict)
    query_params: dict[str, Any] = field(default_factory=dict)
    body: Any = None
    files: list[str] = field(default_factory=list)
    confidence: float = 0.0


@dataclass
class APIResult:
    step: PlannedStep
    status_code: int | None
    ok: bool
    input: dict[str, Any]
    output: Any
    error: str | None = None


@dataclass
class ClarificationField:
    step_index: int
    location: str
    name: str
    label: str
    value: Any
    schema: dict[str, Any] = field(default_factory=dict)
    required: bool = True


@dataclass
class AgentResponse:
    status: Literal["completed", "clarification_required", "failed"]
    message: str
    plan: list[PlannedStep] = field(default_factory=list)
    results: list[APIResult] = field(default_factory=list)
    clarification_id: str | None = None
    clarification_fields: list[ClarificationField] = field(default_factory=list)
