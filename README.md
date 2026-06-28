# MEMS Agent

一个基于 `openapi_mems.json` 的自然语言 MEMS API agent，支持 CLI 和 Web 页面。

## 功能

- 根据用户自然语言任务规划一个或多个 MEMS API 调用步骤。
- 使用 embedding 大模型先对 OpenAPI 端点做语义召回，再结合关键词分数重排，提升相似 API 匹配精度。
- 如果 required 参数缺失或有歧义，会先生成默认参数并要求用户确认；参数完整时直接执行。
- 自动登录 MEMS，注入 `access-token`。
- 使用 SQLite 保存多轮对话 memory。
- `openapi_mems.json` 按文件修改时间自动重新加载。
- OpenAPI 端点 embedding 会缓存到 SQLite；OpenAPI 更新后自动重建缓存。
- CLI 和 Web 都展示 planning、API 输入、输出和执行结果。
- Web 使用 SSE 流式展示执行过程：候选召回、planning、API 调用开始/结束、最终总结会实时更新。
- Web 和 CLI 都支持上传一个或多个附件，multipart API 会使用这些附件。
- 对 JSON 单文件接口，例如 `PbFile.fileContent: array<int>`，会自动读取附件二进制并转成字节整数数组，同时填入 `fileName`、`is_zip=false` 和默认 `op=UPDATE`。

## 安装

```powershell
pip install -r requirements.txt
```

配置在 `config.json`，也可以用环境变量覆盖：

- `MEMS_AGENT_LLM_API_KEY`
- `MEMS_AGENT_LLM_BASE_URL`
- `MEMS_AGENT_LLM_MODEL`
- `MEMS_API_BASE_URL`
- `MEMS_API_USERNAME`
- `MEMS_API_PASSWORD`
- `MEMS_API_SECRET_KEY`
- `MEMS_AGENT_OPENAPI_PATH`
- `MEMS_AGENT_MEMORY_DB`
- `MEMS_AGENT_UPLOADS_DIR`
- `MEMS_AGENT_EMBEDDING_CACHE_DB`
- `MEMS_AGENT_EMBEDDING_MODEL`

## CLI

单次执行：

```powershell
python cli.py "查询所有用户"
```

带附件：

```powershell
python cli.py --file .\points.xlsx "上传这个测点文件"
```

交互模式：

```powershell
python cli.py
```

交互模式里可用 `/file 文件路径` 添加下一轮消息的附件。

## Web

```powershell
python web_app.py
```

然后打开：

```text
http://127.0.0.1:8088
```

Web 页面左侧显示 MEMS 服务连接与认证状态；每轮用户指令下方实时显示该轮 planning 和 API calls。详细输入输出参数默认收起，点击条目可展开。如果需要澄清 required 参数，会弹出确认窗口，用户可以编辑默认值后再执行。

## 结构

- `mems_agent/openapi_loader.py`: OpenAPI 加载、schema 解析、候选 API 检索。
- `mems_agent/embedding_retriever.py`: OpenAPI 端点 embedding 召回与缓存。
- `mems_agent/agent.py`: agent 编排、参数默认值、澄清、执行和总结。
- `mems_agent/mems_client.py`: MEMS 登录、鉴权和 HTTP 调用。
- `mems_agent/memory.py`: SQLite 多轮对话 memory。
- `cli.py`: 命令行入口。
- `web_app.py`: Web 后端入口。
- `web_static/`: 前端页面。

## 验证

已在本机 MEMS 服务上验证：

```powershell
python cli.py "查询所有用户"
python cli.py --file .\uploads\...\point.xlsx "保存测点（单文件形式），用附件中的文件"
```

接口 `GET /api/v1/auth/users` 返回成功，HTTP `200`，查询到 `admin` 和 `user1` 两个用户。
接口 `POST /api/v1/points/models_file` 返回成功，HTTP `200`，`fileContent` 使用附件真实字节数组提交。
