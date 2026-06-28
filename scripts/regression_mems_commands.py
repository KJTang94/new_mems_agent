from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import uuid
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mems_agent.agent import MEMSAgent
from mems_agent.config import load_config
from mems_agent.models import Attachment


COMMANDS = [
    ("保存测点（单文件形式），用point.xlsx", ["point.xlsx"]),
    ("新增测点版本（version=1）", []),
    ("将版本id=1的测点应用到系统", []),
    ("导入所有设备模型文件（多文件形式），cns_test.xlsx，meas_def_test.xlsx，prop_def_test.xlsx，resources_test.xlsx，rsr_def_test.xlsx", ["cns_test.xlsx", "meas_def_test.xlsx", "prop_def_test.xlsx", "resources_test.xlsx", "rsr_def_test.xlsx"]),
    ("新增电气岛版本（version=1）", []),
    ("将版本id=1的电气岛应用到系统", []),
    ("新增报表（多文件形式），dff.xlsx", ["dff.xlsx"]),
    ("重置pscpu", []),
    ("启动pscpu", []),
    ("开始id为60001的报表", []),
    ("查询id为60001的报表执行结果（简洁模式）", []),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--combined", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--only", type=str, default="", help="Comma-separated 1-based command indexes to run")
    args = parser.parse_args()

    agent = MEMSAgent(load_config())
    if args.combined:
        message = "；".join(command for command, _ in COMMANDS)
        file_names = sorted({name for _, names in COMMANDS for name in names})
        run(agent, "regression-combined", message, file_names, args.dry_run)
    else:
        only = {int(item) for item in args.only.split(",") if item.strip()} if args.only else set()
        for index, (message, file_names) in enumerate(COMMANDS, 1):
            if only and index not in only:
                continue
            try:
                run(agent, f"regression-step-{index}", message, file_names, args.dry_run)
            except Exception as exc:
                print("\n===", message)
                print("EXCEPTION:", type(exc).__name__, str(exc)[:500], flush=True)


def run(agent: MEMSAgent, session_id: str, message: str, file_names: list[str], dry_run: bool) -> None:
    attachments = make_attachments(file_names)
    events = []

    def progress(event: str, payload: dict) -> None:
        if event in {"candidates", "plan", "api_call_finished", "final", "clarification_required", "error"}:
            events.append((event, payload))

    if dry_run:
        candidates = agent.retriever.retrieve(message, attachments, limit=12)
        print(json.dumps({"message": message, "candidates": [(ep.operation_id, ep.summary) for ep in candidates]}, ensure_ascii=False, indent=2))
        return

    response = agent.chat(session_id, message, attachments, progress=progress)
    if response.status == "clarification_required":
        values = {
            f"{field.step_index}:{field.location}:{field.name}": field.value
            for field in response.clarification_fields
        }
        response = agent.confirm(session_id, response.clarification_id or "", values, progress=progress)
    print("\n===", message)
    print("status:", response.status)
    print("plan:", [(step.operation_id, step.method, step.path) for step in response.plan])
    print("results:", [(result.step.operation_id, result.status_code, result.ok, str(result.error)[:200] if result.error else "") for result in response.results])
    if response.status == "clarification_required":
        print("clarification:", [(field.name, field.location, field.value) for field in response.clarification_fields])
    print("message:", response.message[:500], flush=True)


def make_attachments(file_names: list[str]) -> list[Attachment]:
    attachments = []
    for name in file_names:
        path = ROOT / "config_files" / name
        attachments.append(
            Attachment(
                id=name,
                filename=name,
                path=path,
                content_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            )
        )
    return attachments


if __name__ == "__main__":
    main()
