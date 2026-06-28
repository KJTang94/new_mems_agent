from __future__ import annotations

import json
import re
from typing import Any

from openai import OpenAI

from .config import LLMConfig


class LLMPlanner:
    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = OpenAI(api_key=config.api_key, base_url=config.base_url, timeout=45.0, max_retries=0)

    def plan(self, *, user_message: str, memory: list[dict[str, Any]], candidates: list[dict[str, Any]], attachments: list[dict[str, Any]]) -> dict[str, Any]:
        ranked_candidates = [{**candidate, "rank": index + 1} for index, candidate in enumerate(candidates)]
        system = (
            "You are a MEMS backend OpenAPI planning engine. Return JSON only. "
            "Choose operation_id only from candidate_apis. candidate_apis are ranked by embedding recall plus lexical reranking; smaller rank means more relevant. "
            "Do not skip a higher-ranked API that matches the user's explicit constraints unless there is a clear reason. "
            "Always honor explicit Chinese constraints such as '\u5355\u6587\u4ef6' (single file), '\u591a\u6587\u4ef6' (multiple files), "
            "'body\u5f62\u5f0f', '\u5b57\u8282\u6570\u7ec4\u5f62\u5f0f', '\u6307\u5b9aid', '\u6240\u6709', '\u7b80\u6d01\u6a21\u5f0f', "
            "'\u5f00\u59cb', '\u542f\u52a8', '\u91cd\u7f6e', '\u7248\u672c'. "
            "If the user says single-file, do not choose a multi-file/multipart/file2 API unless no single-file candidate exists. "
            "If the user says multi-file, do not choose a single-file API unless no multi-file candidate exists. "
            "If attachments are present, files must reference attachment id or filename. access-token is injected by the system. "
            "If all required parameters are present, set needs_clarification=false. "
            "If required parameters are missing or ambiguous, still choose the best API, generate reasonable defaults, and set needs_clarification=true. "
            "For version apply APIs whose body is a plain integer version id, put the integer directly in body. "
            "For flow control start commands, use body {\"StartFlow\": id}. "
            "Output schema: {\"needs_clarification\": boolean, \"clarification_reason\": string, "
            "\"steps\": [{\"operation_id\": string, \"rationale\": string, \"path_params\": object, "
            "\"query_params\": object, \"body\": any, \"files\": string[], \"confidence\": number}], "
            "\"final_response_hint\": string}"
        )
        payload = {
            "user_message": user_message,
            "memory": memory,
            "attachments": attachments,
            "candidate_apis": ranked_candidates,
        }
        completion = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            temperature=0.05,
        )
        content = completion.choices[0].message.content or "{}"
        return _extract_json(content)

    def summarize(self, *, user_message: str, plan: list[dict[str, Any]], results: list[dict[str, Any]]) -> str:
        system = "Summarize the MEMS agent task result in concise Chinese. Include completion status, key outputs, and failures."
        payload = {"user_message": user_message, "plan": plan, "results": results}
        completion = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False, default=str)},
            ],
            temperature=0.2,
        )
        return completion.choices[0].message.content or "任务已执行完成。"


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise
