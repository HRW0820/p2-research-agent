# p2-research-agent

> P2 阶段项目一：研究型 Agent（提问 → 搜索 → 阅读 → 带引用回答）。目标里程碑 M2（2027-01-17）：LangGraph 编排 + MCP 工具 + 50 条黄金测试集评估。

- 起点：从 M1（`p1-fc-agent`，不依赖框架的 FC Agent）搬运核心零件——FastAPI 壳（`app.py` + `sse.py`）、FC 循环（`fc_loop.py` + `calling.py`）、工具层（`tools.py` + `errors.py`）、账本（`budget.py`）、模型层（`llm.py` + `structured.py`）。
- W5 起 `graph.py` 是 LangGraph 版循环：单节点自环图（状态 `AgentState` 带 messages reducer + 节点 `ask_model` + 条件边 `more_to_do`），`graph_events` 的事件形状与 `fc_loop.react_events` 完全一致——`/ask` 换引擎不改协议。S2 起 `build_agent` 收 `checkpointer`（MemorySaver 测试用 / AsyncSqliteSaver 落盘）、`build_gated` 多一道 `human_gate`（`interrupt` 挂起等 `Command(resume=…)`）——杀进程后从盘上检查点恢复。W6 上 MCP，W7 研究循环，W8 评估。
- M1 仓库已冻结，是「不依赖框架」的证据；本仓库在零件上生长。
- 计划与验收：见 `agent-learning/01-计划与追踪/P2-阶段计划.md`。踩坑编号从 P027 起（P001-P026 在 M1 仓库 `pitfalls.md`）。

## 快速开始

需要 Python ≥ 3.13 和 [uv](https://docs.astral.sh/uv/)。命令都在仓库根目录跑。

```bash
uv sync
```

在仓库根目录新建 `.env`，写一行 `DEEPSEEK_API_KEY=你的key`（在 `.gitignore` 里，不会进仓库）。测试不打真电话，没有 key 也能跑：

```bash
uv run pytest -q
```

起服务：

```bash
uv run uvicorn p2_research_agent.app:app --port 8000
```
