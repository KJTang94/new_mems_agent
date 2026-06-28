from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import requests

from .config import MEMSAPIConfig
from .models import APIEndpoint, APIResult, Attachment, PlannedStep
from .openapi_loader import OpenAPILoader


class MEMSClient:
    def __init__(self, config: MEMSAPIConfig, openapi: OpenAPILoader):
        self.config = config
        self.openapi = openapi
        self._token: str | None = None
        self._token_expiry_hint = 0.0
        self.session = requests.Session()

    def call(self, step: PlannedStep, attachments: list[Attachment] | None = None) -> APIResult:
        endpoint = self.openapi.get(step.operation_id)
        if not endpoint:
            return APIResult(step=step, status_code=None, ok=False, input={}, output=None, error=f"Unknown operation_id: {step.operation_id}")

        headers = self._headers_for(endpoint)
        url = self._url(endpoint, step.path_params)
        params = {k: _query_value(v) for k, v in step.query_params.items() if _query_value(v) is not None}
        input_payload: dict[str, Any] = {"method": endpoint.method, "url": url, "headers": _safe_headers(headers), "query": params}

        files_to_close: list[Any] = []
        try:
            request_kwargs: dict[str, Any] = {"headers": headers, "params": params, "timeout": 30}
            if endpoint.request_body:
                content_type = endpoint.request_body.content_type or "application/json"
                if content_type == "multipart/form-data":
                    files = []
                    selected = step.files or [a.id for a in attachments or []]
                    selected_attachments = _select_attachments(selected, attachments or [])
                    for attachment in selected_attachments:
                        if not attachment:
                            continue
                        fh = attachment.path.open("rb")
                        files_to_close.append(fh)
                        files.append(("file", (attachment.filename, fh, attachment.content_type)))
                    request_kwargs["files"] = files
                    input_payload["files"] = [attachment.filename for attachment in selected_attachments]
                elif content_type == "application/octet-stream" and step.files:
                    attachment = _select_attachment(step.files[0], attachments or [])
                    if attachment:
                        fh = attachment.path.open("rb")
                        files_to_close.append(fh)
                        request_kwargs["data"] = fh
                        input_payload["file"] = attachment.filename
                elif content_type == "text/plain":
                    request_kwargs["json"] = step.body
                    input_payload["body"] = step.body
                else:
                    request_kwargs["json"] = step.body
                    input_payload["body"] = compact_for_display(step.body)

            response = self.session.request(endpoint.method, url, **request_kwargs)
            output = _parse_response(response)
            if response.status_code == 401:
                self._token = None
            return APIResult(
                step=replace(step, body=compact_for_display(step.body)),
                status_code=response.status_code,
                ok=200 <= response.status_code < 300,
                input=input_payload,
                output=output,
                error=None if 200 <= response.status_code < 300 else response.text[:1000],
            )
        except Exception as exc:
            return APIResult(step=replace(step, body=compact_for_display(step.body)), status_code=None, ok=False, input=input_payload, output=None, error=str(exc))
        finally:
            for fh in files_to_close:
                fh.close()

    def health_check(self) -> str:
        return self._get_token()

    def _headers_for(self, endpoint: APIEndpoint) -> dict[str, str]:
        headers: dict[str, str] = {}
        needs_token = any(OpenAPILoader.is_auth_header(p) for p in endpoint.parameters)
        if needs_token:
            headers["access-token"] = self._get_token()
        return headers

    def _get_token(self) -> str:
        if self._token and time.time() < self._token_expiry_hint:
            return self._token
        digest = hmac.new(self.config.secret_key.encode(), self.config.password.encode(), hashlib.sha256).digest()
        encrypted_password = base64.b64encode(digest).decode()
        response = self.session.post(
            f"{self.config.base_url}/auth/login",
            json=[self.config.username, encrypted_password],
            timeout=10,
        )
        response.raise_for_status()
        payload = response.json()
        token = payload[0] if isinstance(payload, list) and payload else payload.get("token")
        if not token:
            raise RuntimeError(f"Login response did not contain token: {payload}")
        self._token = token
        self._token_expiry_hint = time.time() + 50 * 60
        return token

    def _url(self, endpoint: APIEndpoint, path_params: dict[str, Any]) -> str:
        path = endpoint.path
        for name, value in path_params.items():
            path = path.replace("{" + name + "}", str(value))
        while "//" in path:
            path = path.replace("//", "/")
        path = path.replace("}}", "}")
        return f"{self.config.base_url}{path.removeprefix('/api/v1') if path.startswith('/api/v1') else path}"


def _parse_response(response: requests.Response) -> Any:
    content_type = response.headers.get("content-type", "")
    if "application/json" in content_type:
        return response.json()
    text = response.text
    try:
        return json.loads(text)
    except Exception:
        return text


def _safe_headers(headers: dict[str, str]) -> dict[str, str]:
    safe = dict(headers)
    if "access-token" in safe:
        safe["access-token"] = safe["access-token"][:24] + "..."
    return safe


def _query_value(value: Any) -> Any:
    if value is None or value == "" or value == [] or value == {}:
        return None
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _select_attachments(refs: list[str], attachments: list[Attachment]) -> list[Attachment]:
    if not refs:
        return attachments
    selected: list[Attachment] = []
    for ref in refs:
        attachment = _select_attachment(ref, attachments)
        if attachment and attachment not in selected:
            selected.append(attachment)
    return selected


def _select_attachment(ref: str, attachments: list[Attachment]) -> Attachment | None:
    ref_text = str(ref)
    by_id = {attachment.id: attachment for attachment in attachments}
    by_name = {attachment.filename: attachment for attachment in attachments}
    by_stem = {Path(attachment.filename).stem: attachment for attachment in attachments}
    if ref_text in by_id:
        return by_id[ref_text]
    if ref_text in by_name:
        return by_name[ref_text]
    if Path(ref_text).name in by_name:
        return by_name[Path(ref_text).name]
    if Path(ref_text).stem in by_stem:
        return by_stem[Path(ref_text).stem]
    return None


def compact_for_display(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: compact_for_display(item) for key, item in value.items()}
    if isinstance(value, list) and len(value) > 80:
        if all(isinstance(item, int) and 0 <= item <= 255 for item in value[:80]):
            return {
                "__type": "byte_array",
                "length": len(value),
                "preview": value[:16],
            }
        return {
            "__type": "array",
            "length": len(value),
            "preview": [compact_for_display(item) for item in value[:10]],
        }
    return value
