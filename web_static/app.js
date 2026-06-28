const sessionId = localStorage.getItem("mems-agent-session") || crypto.randomUUID();
localStorage.setItem("mems-agent-session", sessionId);

const form = document.querySelector("#chatForm");
const messageInput = document.querySelector("#messageInput");
const fileInput = document.querySelector("#fileInput");
const messages = document.querySelector("#messages");
const dialog = document.querySelector("#clarifyDialog");
const clarifyForm = document.querySelector("#clarifyForm");
const clarifyMessage = document.querySelector("#clarifyMessage");
const clarifyFields = document.querySelector("#clarifyFields");
const serviceStatus = document.querySelector("#serviceStatus");
const serviceDetail = document.querySelector("#serviceDetail");

let pendingClarification = null;
let activeRun = null;

refreshHealth();
setInterval(refreshHealth, 15000);

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = messageInput.value.trim();
  if (!message || activeRun) return;

  const files = [...fileInput.files];
  const run = createRun(message, files);
  activeRun = run;
  messageInput.value = "";
  fileInput.value = "";

  const body = new FormData();
  body.append("session_id", sessionId);
  body.append("message", message);
  files.forEach((file) => body.append("files", file));

  setBusy(true);
  run.setStatus("准备发送任务");
  try {
    await streamFetch("/api/chat/stream", { method: "POST", body }, (eventName, payload) => {
      handleRunEvent(run, eventName, payload);
    });
  } catch (error) {
    run.setStatus(`请求失败：${error.message}`, "fail");
  } finally {
    setBusy(false);
    activeRun = null;
  }
});

clarifyForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (event.submitter?.value !== "confirm" || !pendingClarification) {
    dialog.close();
    return;
  }
  const values = {};
  clarifyFields.querySelectorAll("[data-key]").forEach((input) => {
    values[input.dataset.key] = input.value;
  });
  const run = pendingClarification.run;
  dialog.close();
  pendingClarification = null;
  setBusy(true);
  activeRun = run;
  try {
    await streamFetch(
      "/api/confirm/stream",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          clarification_id: run.clarificationId,
          values,
        }),
      },
      (eventName, payload) => handleRunEvent(run, eventName, payload)
    );
  } catch (error) {
    run.setStatus(`确认失败：${error.message}`, "fail");
  } finally {
    setBusy(false);
    activeRun = null;
  }
});

function createRun(message, files) {
  const block = document.createElement("article");
  block.className = "run";
  block.innerHTML = `
    <div class="msg user"></div>
    <div class="runBody">
      <div class="runStatus pending"><span class="spinner"></span><span>等待执行</span></div>
      <div class="sectionBlock planBlock">
        <h3>Planning</h3>
        <div class="planList empty">尚未生成计划</div>
      </div>
      <div class="sectionBlock callsBlock">
        <h3>API calls</h3>
        <div class="callList empty">暂无调用</div>
      </div>
      <div class="msg assistant hidden"></div>
    </div>
  `;
  block.querySelector(".msg.user").textContent = files.length
    ? `${message}\n附件：${files.map((file) => file.name).join(", ")}`
    : message;
  messages.append(block);
  messages.scrollTop = messages.scrollHeight;

  return {
    node: block,
    clarificationId: null,
    setStatus(text, state = "pending") {
      const status = block.querySelector(".runStatus");
      status.className = `runStatus ${state}`;
      status.innerHTML = state === "pending" ? `<span class="spinner"></span><span>${escapeHtml(text)}</span>` : `<span>${escapeHtml(text)}</span>`;
    },
    setPlan(plan) {
      renderPlan(block.querySelector(".planList"), plan || []);
    },
    addOrUpdateCall(index, result, step) {
      renderCall(block.querySelector(".callList"), index, result, step);
    },
    setFinal(text, state) {
      const msg = block.querySelector(".msg.assistant");
      msg.classList.remove("hidden");
      msg.textContent = text || "";
      this.setStatus(state === "completed" ? "执行完成" : "执行结束", state === "completed" ? "ok" : "fail");
    },
  };
}

function handleRunEvent(run, eventName, payload) {
  if (eventName === "status") {
    run.setStatus(payload.message || "执行中");
  } else if (eventName === "candidates") {
    run.setStatus(`已召回 ${payload.operation_ids?.length || 0} 个候选 API`);
  } else if (eventName === "plan") {
    run.setPlan(payload.plan || []);
    run.setStatus("已生成计划，准备调用 API");
  } else if (eventName === "api_call_started") {
    run.addOrUpdateCall(payload.index, null, payload.step);
    run.setStatus(`正在调用 ${payload.step?.operation_id || "API"}`);
  } else if (eventName === "api_call_finished") {
    run.addOrUpdateCall(payload.index, payload.result, payload.result?.step);
  } else if (eventName === "clarification_required") {
    run.clarificationId = payload.clarification_id;
    showClarification(run, payload);
    run.setStatus("等待参数确认", "warn");
  } else if (eventName === "final") {
    run.setPlan(payload.plan || []);
    (payload.results || []).forEach((result, index) => run.addOrUpdateCall(index, result, result.step));
    run.setFinal(payload.message, payload.status);
  } else if (eventName === "error") {
    run.setStatus(payload.message || "执行失败", "fail");
  }
}

function showClarification(run, payload) {
  pendingClarification = { run, payload };
  clarifyMessage.textContent = payload.message || "";
  clarifyFields.innerHTML = "";
  for (const field of payload.clarification_fields || []) {
    const key = `${field.step_index}:${field.location}:${field.name}`;
    const wrapper = document.createElement("div");
    wrapper.className = "field";
    const label = document.createElement("label");
    label.textContent = field.label || key;
    const input = document.createElement(field.location === "body" ? "textarea" : "input");
    input.dataset.key = key;
    if (input.tagName === "INPUT") input.type = "text";
    input.value = typeof field.value === "string" ? field.value : JSON.stringify(field.value, null, 2);
    wrapper.append(label, input);
    clarifyFields.append(wrapper);
  }
  dialog.showModal();
}

async function streamFetch(url, options, onEvent) {
  const response = await fetch(url, options);
  if (!response.ok || !response.body) {
    throw new Error(`HTTP ${response.status}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() || "";
    for (const part of parts) {
      const parsed = parseSSE(part);
      if (parsed.event && parsed.event !== "done") {
        onEvent(parsed.event, parsed.data);
      }
    }
  }
}

function parseSSE(chunk) {
  let event = "message";
  const dataLines = [];
  for (const line of chunk.split("\n")) {
    if (line.startsWith("event:")) event = line.slice(6).trim();
    if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
  }
  const raw = dataLines.join("\n") || "{}";
  return { event, data: JSON.parse(raw) };
}

function renderPlan(container, plan) {
  if (!plan.length) {
    container.className = "planList empty";
    container.textContent = "尚未生成计划";
    return;
  }
  container.className = "planList";
  container.innerHTML = plan
    .map(
      (step, index) => `
        <details class="step">
          <summary>
            <span class="badge">#${index + 1}</span>
            <span class="badge">${escapeHtml(step.method)}</span>
            <strong>${escapeHtml(step.operation_id)}</strong>
            <span>${escapeHtml(step.summary || "")}</span>
          </summary>
          <div class="meta">${escapeHtml(step.path)}</div>
          <pre>${escapeHtml(JSON.stringify(step, null, 2))}</pre>
        </details>
      `
    )
    .join("");
}

function renderCall(container, index, result, step) {
  container.className = "callList";
  let node = container.querySelector(`[data-call-index="${index}"]`);
  if (!node) {
    node = document.createElement("details");
    node.className = "call";
    node.dataset.callIndex = index;
    container.append(node);
  }
  const operation = result?.step?.operation_id || step?.operation_id || "API";
  const status = result ? `${result.status_code || "ERR"}` : "运行中";
  node.innerHTML = `
    <summary>
      <span class="badge">#${index + 1}</span>
      <strong class="${result ? (result.ok ? "ok" : "fail") : ""}">${escapeHtml(status)} ${escapeHtml(operation)}</strong>
    </summary>
    <div class="meta">输入</div>
    <pre>${escapeHtml(JSON.stringify(result?.input || step || {}, null, 2))}</pre>
    <div class="meta">输出</div>
    <pre>${escapeHtml(JSON.stringify(result ? result.output ?? result.error : "等待 API 返回", null, 2))}</pre>
  `;
}

async function refreshHealth() {
  try {
    const response = await fetch("/api/health");
    const payload = await response.json();
    serviceStatus.className = `statusRow ${payload.ok ? "ok" : "fail"}`;
    serviceStatus.innerHTML = `<span class="dot"></span><span>${payload.ok ? "已连接" : "连接异常"}</span>`;
    serviceDetail.textContent = payload.ok ? "MEMS API 登录正常" : payload.error || "MEMS API 不可用";
  } catch (error) {
    serviceStatus.className = "statusRow fail";
    serviceStatus.innerHTML = `<span class="dot"></span><span>连接异常</span>`;
    serviceDetail.textContent = error.message;
  }
}

function setBusy(busy) {
  form.querySelector("button").disabled = busy;
  form.querySelector("button").textContent = busy ? "执行中" : "发送";
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (char) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#039;",
  })[char]);
}
