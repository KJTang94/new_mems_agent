from __future__ import annotations

import argparse
import json
import mimetypes
import uuid
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty
from rich.table import Table

from mems_agent.agent import MEMSAgent
from mems_agent.config import load_config
from mems_agent.models import Attachment


console = Console()


def main() -> None:
    parser = argparse.ArgumentParser(description="MEMS natural-language agent CLI")
    parser.add_argument("--session", default="cli", help="Conversation session id")
    parser.add_argument("--config", default="config.json", help="Config JSON path")
    parser.add_argument("--file", action="append", default=[], help="Attachment file path. Can be repeated.")
    parser.add_argument("message", nargs="*", help="One-shot user instruction. Omit for interactive mode.")
    args = parser.parse_args()

    agent = MEMSAgent(load_config(args.config))
    if args.message:
        run_once(agent, args.session, " ".join(args.message), args.file)
        return

    console.print(Panel("MEMS Agent CLI. 输入自然语言任务；输入 /exit 退出；输入 /file 路径 添加附件。", title="Ready"))
    files: list[str] = []
    while True:
        message = console.input("[bold cyan]you> [/]")
        if message.strip() in {"/exit", "exit", "quit"}:
            break
        if message.startswith("/file "):
            files.append(message[6:].strip().strip('"'))
            console.print(f"已添加附件: {files[-1]}")
            continue
        run_once(agent, args.session, message, files)
        files = []


def run_once(agent: MEMSAgent, session_id: str, message: str, file_paths: list[str]) -> None:
    attachments = make_attachments(file_paths)
    response = agent.chat(session_id, message, attachments)
    render_plan(response.plan)
    if response.status == "clarification_required":
        console.print(Panel(response.message, title="需要确认参数", style="yellow"))
        values = {}
        for field in response.clarification_fields:
            key = f"{field.step_index}:{field.location}:{field.name}"
            default = json.dumps(field.value, ensure_ascii=False) if not isinstance(field.value, str) else field.value
            entered = console.input(f"{field.label}\n默认 [{default}]: ")
            values[key] = entered if entered.strip() else field.value
        response = agent.confirm(session_id, response.clarification_id or "", values)
    render_results(response)


def make_attachments(file_paths: list[str]) -> list[Attachment]:
    attachments = []
    for file_path in file_paths:
        path = Path(file_path).expanduser().resolve()
        attachments.append(
            Attachment(
                id=uuid.uuid4().hex,
                filename=path.name,
                path=path,
                content_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            )
        )
    return attachments


def render_plan(plan) -> None:
    if not plan:
        return
    table = Table(title="Planning")
    table.add_column("#")
    table.add_column("Operation")
    table.add_column("Method")
    table.add_column("Path")
    table.add_column("Reason")
    for index, step in enumerate(plan, 1):
        table.add_row(str(index), step.operation_id, step.method, step.path, step.rationale)
    console.print(table)


def render_results(response) -> None:
    console.print(Panel(response.message, title=response.status))
    for index, result in enumerate(response.results, 1):
        console.print(Panel(Pretty(asdict(result), expand_all=False), title=f"API Result #{index}"))


if __name__ == "__main__":
    main()
