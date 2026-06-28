from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Callable

from .config import AppConfig
from .embedding_retriever import EmbeddingRetriever
from .llm import LLMPlanner
from .memory import ConversationMemory
from .mems_client import MEMSClient, compact_for_display
from .models import AgentResponse, APIEndpoint, APIResult, Attachment, ClarificationField, PlannedStep
from .openapi_loader import OpenAPILoader


ProgressCallback = Callable[[str, dict[str, Any]], None]


class MEMSAgent:
    def __init__(self, config: AppConfig):
        self.config = config
        self.openapi = OpenAPILoader(config.agent.openapi_path)
        self.memory = ConversationMemory(config.agent.memory_db)
        self.llm = LLMPlanner(config.llm)
        self.client = MEMSClient(config.mems_api, self.openapi)
        self.retriever = EmbeddingRetriever(config.llm, self.openapi, config.agent.embedding_cache_db, config.agent.embedding_model)

    def chat(
        self,
        session_id: str,
        message: str,
        attachments: list[Attachment] | None = None,
        progress: ProgressCallback | None = None,
    ) -> AgentResponse:
        attachments = attachments or []
        self.memory.add_message(session_id, "user", message, {"attachments": [asdict_attachment(a) for a in attachments]})
        recent = self.memory.recent_messages(session_id)
        emit(progress, "status", {"message": "Retrieving candidate APIs with embeddings"})
        sub_tasks = split_user_tasks(message)
        candidates = self._retrieve_candidates(message, sub_tasks, recent, attachments)
        if not candidates:
            candidates = self.openapi.top_candidates(message, limit=24)
        emit(progress, "candidates", {"operation_ids": [ep.operation_id for ep in candidates]})
        emit(progress, "status", {"message": "Planning API steps"})
        plan_payload = self._plan_with_fallback(message, sub_tasks, recent, attachments, candidates, progress)
        steps = self._normalize_steps(plan_payload.get("steps", []), candidates)
        self._hydrate_attachment_inputs(steps, attachments)
        emit(progress, "plan", {"plan": [asdict(_display_step(step)) for step in steps]})
        fields = self._required_clarification_fields(steps)
        llm_wants_clarification = bool(plan_payload.get("needs_clarification"))
        if fields or llm_wants_clarification:
            clarification_id = uuid.uuid4().hex
            if not fields:
                fields = self._editable_fields_for_steps(steps)
            self.memory.save_pending(
                clarification_id,
                session_id,
                {
                    "message": message,
                    "steps": [asdict(_pending_step(s)) for s in steps],
                    "attachments": [asdict_attachment(a) for a in attachments],
                },
            )
            response = AgentResponse(
                status="clarification_required",
                message=plan_payload.get("clarification_reason") or "I matched the API, but need you to confirm parameters before execution.",
                plan=[_display_step(s) for s in steps],
                clarification_id=clarification_id,
                clarification_fields=fields,
            )
            self.memory.add_message(session_id, "assistant", response.message, {"status": response.status, "plan": [asdict(s) for s in response.plan]})
            emit(progress, "clarification_required", serialize_response(response))
            return response
        return self._execute_and_summarize(session_id, message, steps, attachments, progress)

    def confirm(self, session_id: str, clarification_id: str, values: dict[str, Any], progress: ProgressCallback | None = None) -> AgentResponse:
        pending = self.memory.pop_pending(clarification_id, session_id)
        if not pending:
            return AgentResponse(status="failed", message="Clarification request expired or does not exist.")
        steps = [PlannedStep(**step) for step in pending["steps"]]
        self._apply_clarification_values(steps, values)
        attachments = [
            Attachment(id=a["id"], filename=a["filename"], path=Path(a["path"]), content_type=a.get("content_type", "application/octet-stream"))
            for a in pending.get("attachments", [])
        ]
        self._hydrate_attachment_inputs(steps, attachments)
        emit(progress, "plan", {"plan": [asdict(_display_step(step)) for step in steps]})
        return self._execute_and_summarize(session_id, pending["message"], steps, attachments, progress)

    def service_health(self) -> dict[str, Any]:
        try:
            token = self.client.health_check()
            return {"ok": True, "mems": True, "authenticated": bool(token)}
        except Exception as exc:
            return {"ok": False, "mems": False, "authenticated": False, "error": str(exc)}

    def _retrieve_candidates(
        self,
        message: str,
        sub_tasks: list[str],
        recent: list[dict[str, Any]],
        attachments: list[Attachment],
    ) -> list[APIEndpoint]:
        merged: dict[str, APIEndpoint] = {}
        for query in [message] + [task for task in sub_tasks if task != message]:
            query_text = f"{query} {_memory_text(recent)}".strip()
            for endpoint in self.retriever.retrieve(query_text, attachments, limit=12):
                merged.setdefault(endpoint.operation_id, endpoint)
        return list(merged.values())[:36]

    def _plan_with_fallback(
        self,
        message: str,
        sub_tasks: list[str],
        recent: list[dict[str, Any]],
        attachments: list[Attachment],
        candidates: list[APIEndpoint],
        progress: ProgressCallback | None,
    ) -> dict[str, Any]:
        if len(sub_tasks) > 1:
            emit(progress, "status", {"message": f"Planning {len(sub_tasks)} sub-tasks with per-step embedding recall"})
            return self._fallback_plan(message, sub_tasks, attachments)
        try:
            plan_payload = self.llm.plan(
                user_message=message,
                memory=recent,
                attachments=[asdict_attachment(a) for a in attachments],
                candidates=[self.openapi.to_llm_tool_doc(ep) for ep in candidates],
            )
            if plan_payload.get("steps"):
                return plan_payload
        except Exception as exc:
            emit(progress, "status", {"message": f"LLM planning unavailable, using ranked API fallback: {exc}"})
        return self._fallback_plan(message, sub_tasks, attachments)

    def _fallback_plan(self, message: str, sub_tasks: list[str], attachments: list[Attachment]) -> dict[str, Any]:
        steps: list[dict[str, Any]] = []
        for task in sub_tasks:
            candidates = self.retriever.retrieve(task, attachments, limit=8)
            if not candidates:
                candidates = self.openapi.top_candidates(task, limit=8)
            if not candidates:
                continue
            endpoint = _choose_candidate_for_task(task, candidates)
            steps.append(self._fallback_step(task, endpoint, attachments))
        if not steps:
            candidates = self.retriever.retrieve(message, attachments, limit=1) or self.openapi.top_candidates(message, limit=1)
            if candidates:
                steps.append(self._fallback_step(message, _choose_candidate_for_task(message, candidates), attachments))
        return {
            "needs_clarification": False,
            "clarification_reason": "",
            "steps": steps,
            "final_response_hint": "Generated by local ranked API fallback.",
        }

    def _fallback_step(self, task: str, endpoint: APIEndpoint, attachments: list[Attachment]) -> dict[str, Any]:
        body: Any = None
        if endpoint.request_body and endpoint.request_body.content_type != "multipart/form-data":
            body = default_for_schema(endpoint.request_body.schema, "body", endpoint.request_body.description, endpoint=endpoint)
        version_or_id = _extract_named_int(task, ["version", "version_id", "版本id", "版本", "id"])
        if endpoint.request_body:
            schema = endpoint.request_body.schema
            if endpoint.request_body.content_type == "text/plain" and version_or_id is not None:
                body = version_or_id
            elif _schema_is_commit_note(schema) and isinstance(body, dict):
                body["version"] = _extract_named_int(task, ["version", "版本"]) or body.get("version") or 1
            elif _schema_is_flow_control(schema):
                flow_id = _extract_named_int(task, ["id", "报表id", "flow_id"]) or _extract_first_int(task, default=None)
                if "停止" in task or "stop" in task.lower():
                    body = {"StopFlow": flow_id} if flow_id is not None else "Stop"
                elif flow_id is not None:
                    body = {"StartFlow": flow_id}
                else:
                    body = "Start"
        query_params: dict[str, Any] = {}
        path_params: dict[str, Any] = {}
        for param in endpoint.parameters:
            if self.openapi.is_auth_header(param):
                continue
            target = path_params if param.location == "path" else query_params if param.location == "query" else None
            if target is None:
                continue
            extracted = _extract_param_value(task, param.name, param.schema)
            if extracted is not None:
                target[param.name] = extracted
            elif param.required:
                target[param.name] = default_for_schema(param.schema, param.name, param.description)
            elif param.name == "date" and _query_needs_default_date(task, endpoint):
                target[param.name] = default_for_schema(param.schema, param.name, param.description)
        return {
            "operation_id": endpoint.operation_id,
            "rationale": "Selected by embedding recall and local schema-based planning fallback.",
            "path_params": path_params,
            "query_params": query_params,
            "body": body,
            "files": _matching_attachment_ids(task, attachments),
            "confidence": 0.72,
        }

    def _execute_and_summarize(
        self,
        session_id: str,
        message: str,
        steps: list[PlannedStep],
        attachments: list[Attachment],
        progress: ProgressCallback | None = None,
    ) -> AgentResponse:
        results: list[APIResult] = []
        for index, step in enumerate(steps):
            emit(progress, "api_call_started", {"index": index, "step": asdict(_display_step(step))})
            result = self.client.call(step, attachments)
            results.append(result)
            emit(progress, "api_call_finished", {"index": index, "result": asdict(result)})
            if not result.ok:
                break
        display_steps = [_display_step(step) for step in steps]
        emit(progress, "status", {"message": "Summarizing results"})
        status = "completed" if all(r.ok for r in results) else "failed"
        try:
            summary = self.llm.summarize(
                user_message=message,
                plan=[asdict(s) for s in display_steps],
                results=[asdict(r) for r in results],
            )
        except Exception:
            summary = local_summary(message, display_steps, results, status)
        self.memory.add_message(session_id, "assistant", summary, {"status": status, "plan": [asdict(s) for s in display_steps], "results": [asdict(r) for r in results]})
        response = AgentResponse(status=status, message=summary, plan=display_steps, results=results)
        emit(progress, "final", serialize_response(response))
        return response

    def _normalize_steps(self, raw_steps: list[dict[str, Any]], candidates: list[APIEndpoint]) -> list[PlannedStep]:
        candidate_by_id = {ep.operation_id: ep for ep in candidates}
        steps: list[PlannedStep] = []
        for raw in raw_steps:
            operation_id = raw.get("operation_id")
            endpoint = self.openapi.get(operation_id) or candidate_by_id.get(operation_id)
            if not endpoint:
                continue
            steps.append(
                PlannedStep(
                    operation_id=endpoint.operation_id,
                    method=endpoint.method,
                    path=endpoint.path,
                    summary=endpoint.summary,
                    rationale=raw.get("rationale", ""),
                    path_params=raw.get("path_params") or {},
                    query_params=raw.get("query_params") or {},
                    body=raw.get("body", None),
                    files=raw.get("files") or [],
                    confidence=float(raw.get("confidence") or 0),
                )
            )
        if not steps and candidates:
            ep = candidates[0]
            steps.append(PlannedStep(operation_id=ep.operation_id, method=ep.method, path=ep.path, summary=ep.summary, confidence=0.2))
        for step in steps:
            self._fill_defaults(step)
            self._coerce_step(step)
        return steps

    def _coerce_step(self, step: PlannedStep) -> None:
        endpoint = self.openapi.get(step.operation_id)
        if not endpoint or not endpoint.request_body:
            return
        schema = endpoint.request_body.schema
        content_type = endpoint.request_body.content_type
        if schema.get("format") == "binary" and _json_binary_schema(endpoint):
            step.body = default_for_schema(schema, "body", endpoint.request_body.description, endpoint=endpoint)
        elif schema.get("format") == "binary" and (not _is_byte_array(step.body) or _is_fixed_binary_endpoint(endpoint)):
            step.body = default_for_schema(schema, "body", endpoint.request_body.description, endpoint=endpoint)
        if content_type == "text/plain":
            step.body = _extract_first_int(step.body, default=1)
            generated_defaults = getattr(step, "_generated_defaults", set())
            generated_defaults.discard("body:body")
            setattr(step, "_generated_defaults", generated_defaults)
        if _schema_is_commit_note(schema) and isinstance(step.body, dict):
            if step.body.get("version") in (None, ""):
                step.body["version"] = 1
            if step.body.get("note") in (None, ""):
                step.body["note"] = "agent commit"
            if step.body.get("tree_id") in (None, "") or _looks_like_placeholder(step.body.get("tree_id")):
                step.body["tree_id"] = _default_tree_id(endpoint)
        if _schema_is_flow_control(schema):
            value = _extract_first_int(step.body, default=None)
            if isinstance(step.body, dict) and any(k in step.body for k in ["StartFlow", "StartFlows", "StopFlow", "StopFlows"]):
                return
            if value is not None:
                step.body = {"StartFlow": value}

    def _hydrate_attachment_inputs(self, steps: list[PlannedStep], attachments: list[Attachment]) -> None:
        if not attachments:
            return
        for step in steps:
            endpoint = self.openapi.get(step.operation_id)
            if not endpoint or not endpoint.request_body:
                continue
            schema = endpoint.request_body.schema
            if not _schema_accepts_files(schema) and endpoint.request_body.content_type != "multipart/form-data":
                continue
            if not step.files:
                step.files = [attachment.id for attachment in attachments]
            if endpoint.request_body.content_type == "multipart/form-data":
                continue
            if endpoint.request_body.content_type != "application/json":
                continue
            body = step.body if isinstance(step.body, dict) else default_for_schema(schema, "body", endpoint.request_body.description)
            if not isinstance(body, dict):
                continue
            changed = _fill_file_fields_from_attachments(body, schema, step.files, attachments)
            if changed:
                step.body = body
                generated_defaults = getattr(step, "_generated_defaults", set())
                generated_defaults.discard("body:body")
                setattr(step, "_generated_defaults", generated_defaults)

    def _fill_defaults(self, step: PlannedStep) -> None:
        endpoint = self.openapi.get(step.operation_id)
        if not endpoint:
            return
        generated_defaults = getattr(step, "_generated_defaults", set())
        for param in endpoint.parameters:
            if self.openapi.is_auth_header(param):
                continue
            if not param.required:
                continue
            target = step.path_params if param.location == "path" else step.query_params if param.location == "query" else None
            if target is not None and param.name not in target:
                target[param.name] = default_for_schema(param.schema, param.name, param.description)
                generated_defaults.add(f"{param.location}:{param.name}")
        if endpoint.request_body and endpoint.request_body.required and step.body is None and endpoint.request_body.content_type != "multipart/form-data":
            step.body = default_for_schema(endpoint.request_body.schema, "body", endpoint.request_body.description, endpoint=endpoint)
            generated_defaults.add("body:body")
        setattr(step, "_generated_defaults", generated_defaults)

    def _required_clarification_fields(self, steps: list[PlannedStep]) -> list[ClarificationField]:
        fields: list[ClarificationField] = []
        for index, step in enumerate(steps):
            endpoint = self.openapi.get(step.operation_id)
            if not endpoint:
                continue
            for param in endpoint.parameters:
                if not param.required or self.openapi.is_auth_header(param):
                    continue
                value = (step.path_params if param.location == "path" else step.query_params if param.location == "query" else {}).get(param.name)
                generated_defaults = getattr(step, "_generated_defaults", set())
                if _is_missing_or_placeholder(value) or f"{param.location}:{param.name}" in generated_defaults:
                    fields.append(_field(index, param.location, param.name, value, param.schema, param.required, param.description))
            if endpoint.request_body and endpoint.request_body.required:
                if endpoint.request_body.content_type == "multipart/form-data":
                    if not step.files:
                        fields.append(_field(index, "files", "file", [], endpoint.request_body.schema, True, endpoint.request_body.description))
                elif _is_missing_or_placeholder(step.body) or "body:body" in getattr(step, "_generated_defaults", set()):
                    fields.append(_field(index, "body", "body", step.body, endpoint.request_body.schema, True, endpoint.request_body.description))
        return fields

    def _editable_fields_for_steps(self, steps: list[PlannedStep]) -> list[ClarificationField]:
        fields: list[ClarificationField] = []
        for index, step in enumerate(steps):
            endpoint = self.openapi.get(step.operation_id)
            if not endpoint:
                continue
            for param in endpoint.parameters:
                if self.openapi.is_auth_header(param):
                    continue
                value = (step.path_params if param.location == "path" else step.query_params if param.location == "query" else {}).get(param.name)
                fields.append(_field(index, param.location, param.name, value, param.schema, param.required, param.description))
            if endpoint.request_body and endpoint.request_body.required and endpoint.request_body.content_type != "multipart/form-data":
                fields.append(_field(index, "body", "body", step.body, endpoint.request_body.schema, True, endpoint.request_body.description))
        return fields

    def _apply_clarification_values(self, steps: list[PlannedStep], values: dict[str, Any]) -> None:
        for key, value in values.items():
            try:
                step_index_s, location, name = key.split(":", 2)
                step = steps[int(step_index_s)]
            except Exception:
                continue
            if isinstance(value, str):
                value = _parse_value(value)
            if location == "path":
                step.path_params[name] = value
            elif location == "query":
                step.query_params[name] = value
            elif location == "body":
                step.body = value
            elif location == "files":
                step.files = value if isinstance(value, list) else [str(value)]


def default_for_schema(schema: dict[str, Any], name: str, description: str = "", endpoint: APIEndpoint | None = None) -> Any:
    if schema.get("format") == "binary":
        if endpoint and _json_binary_schema(endpoint):
            return [[], []]
        return list(json.dumps([[], []]).encode("utf-8"))
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = next((t for t in schema_type if t != "null"), schema_type[0] if schema_type else "string")
    if "enum" in schema and schema["enum"]:
        return schema["enum"][0]
    if "prefixItems" in schema:
        return [default_for_schema(item, f"{name}_{i}", endpoint=endpoint) for i, item in enumerate(schema["prefixItems"])]
    if schema_type == "array":
        return []
    if schema_type == "object" or "properties" in schema:
        required = set(schema.get("required", []))
        result = {
            prop: default_for_schema(prop_schema, prop, prop_schema.get("description", ""), endpoint=endpoint)
            for prop, prop_schema in (schema.get("properties", {}) or {}).items()
            if prop in required
        }
        if {"version", "note", "tree_id"}.issubset(set(schema.get("properties", {}).keys())):
            result.setdefault("version", 1)
            result.setdefault("note", "agent commit")
            result.setdefault("tree_id", _default_tree_id(endpoint))
        return result
    if schema_type in {"integer", "number"}:
        return schema.get("minimum", 0)
    if schema_type == "boolean":
        return False
    if "时间" in description and "yyyy-MM-dd" in description:
        return "2026-06-28"
    if "ids" == name or "列表" in description:
        return "1"
    return ""


def split_user_tasks(message: str) -> list[str]:
    text = message.strip()
    if not text:
        return []
    parts = [
        part.strip(" ;；.。")
        for part in re.split(r"(?:^|[;；\n])\s*(?:\d+[.)、.]\s*)?", text)
        if part.strip(" ;；.。")
    ]
    if len(parts) <= 1:
        numbered = re.findall(r"(?:^|[;；]\s*)\d+[.)、.]?\s*([^;；]+)", text)
        parts = [part.strip(" ;；.。") for part in numbered if part.strip(" ;；.。")] or [text]
    return parts or [text]


def local_summary(message: str, steps: list[PlannedStep], results: list[APIResult], status: str) -> str:
    lines = [f"任务{'完成' if status == 'completed' else '未完成'}。"]
    if steps:
        lines.append("执行计划：" + " -> ".join(step.operation_id for step in steps))
    if results:
        ok_count = sum(1 for result in results if result.ok)
        lines.append(f"API 调用结果：{ok_count}/{len(results)} 成功。")
        for index, result in enumerate(results, 1):
            outcome = "成功" if result.ok else "失败"
            detail = f"{index}. {result.step.operation_id}: {result.status_code or 'ERR'} {outcome}"
            if result.error:
                detail += f"，错误：{result.error[:200]}"
            lines.append(detail)
    else:
        lines.append("没有实际 API 调用结果。")
    return "\n".join(lines)


def asdict_attachment(attachment: Attachment) -> dict[str, Any]:
    return {
        "id": attachment.id,
        "filename": attachment.filename,
        "path": str(attachment.path),
        "content_type": attachment.content_type,
    }


def serialize_response(response: AgentResponse) -> dict[str, Any]:
    return asdict(response)


def emit(progress: ProgressCallback | None, event: str, payload: dict[str, Any]) -> None:
    if progress:
        progress(event, payload)


def _select_attachment(file_refs: list[str], attachments: list[Attachment]) -> Attachment | None:
    if not attachments:
        return None
    if not file_refs:
        return attachments[0]
    by_id = {attachment.id: attachment for attachment in attachments}
    by_name = {attachment.filename: attachment for attachment in attachments}
    by_stem = {Path(attachment.filename).stem: attachment for attachment in attachments}
    for ref in file_refs:
        ref_text = str(ref)
        if ref_text in by_id:
            return by_id[ref_text]
        if ref_text in by_name:
            return by_name[ref_text]
        if Path(ref_text).name in by_name:
            return by_name[Path(ref_text).name]
        if Path(ref_text).stem in by_stem:
            return by_stem[Path(ref_text).stem]
    return attachments[0]


def _matching_attachment_ids(task: str, attachments: list[Attachment]) -> list[str]:
    if not attachments:
        return []
    task_l = task.lower()
    matched = [
        attachment.id
        for attachment in attachments
        if attachment.filename.lower() in task_l or Path(attachment.filename).stem.lower() in task_l
    ]
    return matched or [attachment.id for attachment in attachments]


def _choose_candidate_for_task(task: str, candidates: list[APIEndpoint]) -> APIEndpoint:
    task_l = task.lower()

    def score(endpoint: APIEndpoint) -> float:
        text = f"{endpoint.operation_id} {endpoint.path} {endpoint.summary} {endpoint.description}".lower()
        value = 0.0
        if "版本" in task and "应用" in task and "/version" in endpoint.path:
            value += 80.0
        if "测点" in task and ("points" in endpoint.path or "测点" in text):
            value += 30.0
        if "电气岛" in task and ("island" in endpoint.path or "devices" in endpoint.path or "电气岛" in text):
            value += 30.0
        if ("开始" in task or "停止" in task) and "报表" in task and "controls" in endpoint.path:
            value += 90.0
        if "查询" in task and "简洁模式" in task and "brief" in text:
            value += 90.0
        if "启动" in task and "pscpu" in task_l and endpoint.path.endswith("/pscpu/start"):
            value += 90.0
        if "重置" in task and "pscpu" in task_l and endpoint.path.endswith("/pscpu/reset"):
            value += 90.0
        if "单文件" in task and ("单文件" in endpoint.summary or "file2" not in endpoint.path):
            value += 20.0
        if "多文件" in task and ("多文件" in endpoint.summary or "file2" in endpoint.path):
            value += 20.0
        return value

    return max(enumerate(candidates), key=lambda item: (score(item[1]), -item[0]))[1]


def _fill_file_fields_from_attachments(body: dict[str, Any], schema: dict[str, Any], file_refs: list[str], attachments: list[Attachment]) -> bool:
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    if "files" in properties:
        selected = _select_attachments(file_refs, attachments)
        body["files"] = [_pb_file_from_attachment(attachment) for attachment in selected]
        return bool(selected)
    attachment = _select_attachment(file_refs, attachments)
    if not attachment:
        return False
    return _fill_file_fields_from_attachment(body, schema, attachment)


def _fill_file_fields_from_attachment(body: dict[str, Any], schema: dict[str, Any], attachment: Attachment) -> bool:
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    changed = False
    for key, prop_schema in properties.items():
        normalized = _normalize_field_name(key)
        if _is_file_content_field(key, prop_schema):
            body[key] = list(attachment.path.read_bytes())
            changed = True
        elif normalized in {"filename", "name"} and _looks_like_file_schema(properties):
            body[key] = attachment.filename
            changed = True
        elif normalized in {"iszip", "zip"} and _looks_like_file_schema(properties) and body.get(key) in {None, ""}:
            body[key] = False
            changed = True
        elif normalized == "op" and _looks_like_file_schema(properties) and body.get(key) in {None, ""}:
            body[key] = _default_file_operation(prop_schema)
            changed = True
    if not changed and "fileContent" in body and _is_missing_or_placeholder(body.get("fileContent")):
        body["fileContent"] = list(attachment.path.read_bytes())
        body.setdefault("fileName", attachment.filename)
        body.setdefault("is_zip", False)
        body.setdefault("op", "UPDATE")
        changed = True
    return changed


def _select_attachments(file_refs: list[str], attachments: list[Attachment]) -> list[Attachment]:
    if not file_refs:
        return attachments
    selected: list[Attachment] = []
    for ref in file_refs:
        attachment = _select_attachment([ref], attachments)
        if attachment and attachment not in selected:
            selected.append(attachment)
    return selected or attachments


def _pb_file_from_attachment(attachment: Attachment) -> dict[str, Any]:
    return {
        "fileContent": list(attachment.path.read_bytes()),
        "fileName": attachment.filename,
        "is_zip": False,
        "op": "UPDATE",
    }


def _is_file_content_field(name: str, schema: dict[str, Any]) -> bool:
    normalized = _normalize_field_name(name)
    if normalized in {"filecontent", "content", "bytes", "data"} and "file" in normalized + name.lower():
        return True
    if normalized != "filecontent":
        return False
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = [t for t in schema_type if t != "null"]
    return schema_type == "array" or (isinstance(schema_type, list) and "array" in schema_type)


def _looks_like_file_schema(properties: dict[str, Any]) -> bool:
    return any(_normalize_field_name(name) == "filecontent" for name in properties)


def _schema_accepts_files(schema: dict[str, Any]) -> bool:
    if not isinstance(schema, dict):
        return False
    properties = schema.get("properties", {}) or {}
    if "files" in properties:
        return True
    if any(_normalize_field_name(name) == "filecontent" for name in properties):
        return True
    return any(_schema_accepts_files(value) for value in properties.values() if isinstance(value, dict))


def _normalize_field_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _default_file_operation(schema: dict[str, Any]) -> str:
    enum_values = schema.get("enum")
    if enum_values:
        return "UPDATE" if "UPDATE" in enum_values else enum_values[0]
    for option in schema.get("oneOf", []) or []:
        enum_values = option.get("enum") if isinstance(option, dict) else None
        if enum_values:
            return "UPDATE" if "UPDATE" in enum_values else enum_values[0]
    return "UPDATE"


def _default_tree_id(endpoint: APIEndpoint | None) -> str:
    if endpoint:
        text = f"{endpoint.operation_id} {endpoint.path} {endpoint.summary}"
        if "points" in endpoint.path or "测点" in text:
            return "1_point_version"
        if "devices" in endpoint.path or "island" in endpoint.path or "电气岛" in text:
            return "1_dev_version"
        if "aoes" in endpoint.path or "AOE" in text:
            return "memsAoeSettingTreeId"
    return "1_point_version"


def _schema_is_commit_note(schema: dict[str, Any]) -> bool:
    props = set((schema.get("properties") or {}).keys())
    return {"version", "note", "tree_id"}.issubset(props)


def _schema_is_flow_control(schema: dict[str, Any]) -> bool:
    return any(isinstance(option, dict) and "StartFlow" in (option.get("properties") or {}) for option in schema.get("oneOf", []) or [])


def _extract_first_int(value: Any, default: int | None = 0) -> int | None:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, dict):
        for key in ["version", "id", "version_id", "StartFlow", "flow_id", "body"]:
            if key in value:
                found = _extract_first_int(value[key], default=None)
                if found is not None:
                    return found
        for item in value.values():
            found = _extract_first_int(item, default=None)
            if found is not None:
                return found
        return default
    if isinstance(value, list):
        for item in value:
            found = _extract_first_int(item, default=None)
            if found is not None:
                return found
        return default
    if isinstance(value, str):
        match = re.search(r"\d+", value)
        return int(match.group(0)) if match else default
    return default


def _extract_named_int(text: str, names: list[str]) -> int | None:
    for name in names:
        escaped = re.escape(name)
        patterns = [
            rf"{escaped}\s*[=:：]\s*(\d+)",
            rf"{escaped}\s*为\s*(\d+)",
            rf"{escaped}\s*是\s*(\d+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, flags=re.I)
            if match:
                return int(match.group(1))
    return None


def _extract_param_value(text: str, name: str, schema: dict[str, Any]) -> Any:
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        schema_type = next((item for item in schema_type if item != "null"), schema_type[0] if schema_type else "string")
    if schema_type in {"integer", "number"} or name.lower() in {"id", "version", "source", "start", "end"}:
        return _extract_named_int(text, [name, f"{name}为", f"{name}是"]) if name.lower() != "id" else _extract_named_int(text, [name, "报表id", "测点id"])
    if schema_type == "boolean":
        lower = text.lower()
        if name == "last_only" and ("最新" in text or "last_only" in lower):
            return True
        if name in lower:
            return True
    match = re.search(rf"{re.escape(name)}\s*[=:：]\s*([^,，;；\s]+)", text, flags=re.I)
    return match.group(1) if match else None


def _query_needs_default_date(task: str, endpoint: APIEndpoint) -> bool:
    if "查询" not in task and "query" not in task.lower():
        return False
    param_names = {param.name for param in endpoint.parameters if param.location == "query"}
    return "date" in param_names and ("start" in param_names or "end" in param_names)


def _field(step_index: int, location: str, name: str, value: Any, schema: dict[str, Any], required: bool, description: str) -> ClarificationField:
    return ClarificationField(
        step_index=step_index,
        location=location,
        name=name,
        label=f"{name} ({location})" + (f" - {description}" if description else ""),
        value=value,
        schema=schema,
        required=required,
    )


def _is_missing_or_placeholder(value: Any) -> bool:
    return value is None or value == "" or value == [] or value == {} or _looks_like_placeholder(value)


def _is_byte_array(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, int) and 0 <= item <= 255 for item in value)


def _is_fixed_binary_endpoint(endpoint: APIEndpoint) -> bool:
    return endpoint.path.endswith("/pscpu/start")


def _json_binary_schema(endpoint: APIEndpoint) -> bool:
    return bool(endpoint.request_body and endpoint.request_body.content_type == "application/json" and endpoint.request_body.schema.get("format") == "binary")


def _looks_like_placeholder(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    stripped = value.strip()
    return stripped.startswith("<") and stripped.endswith(">")


def _parse_value(value: str) -> Any:
    stripped = value.strip()
    if stripped == "":
        return ""
    try:
        return json.loads(stripped)
    except Exception:
        return value


def _display_step(step: PlannedStep) -> PlannedStep:
    return replace(step, body=compact_for_display(step.body))


def _pending_step(step: PlannedStep) -> PlannedStep:
    body = step.body
    if isinstance(body, dict):
        body = {key: ([] if _normalize_field_name(key) == "filecontent" else value) for key, value in body.items()}
    return replace(step, body=body)


def _memory_text(messages: list[dict[str, Any]]) -> str:
    return " ".join(m.get("content", "") for m in messages[-6:])
