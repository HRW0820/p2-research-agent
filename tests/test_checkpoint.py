"""W5-S2 规格：graph.py 的检查点与中断 —— MemorySaver 版（11 条，没有一条花过钱）。

要做什么：
1. build_agent 加 checkpointer 参数（默认 None = 不存盘，行为和 S1 完全一样）
2. human_gate 节点：interrupt() 挂起等人工答案，resume 接着走
3. run_gated：带 gate 的图入口——第一遍跑到 gate 挂起；Command(resume=...) 恢复
4. 检查点语义：thread_id 隔离（两个线程互不串）；step 跨恢复续数；旧事件不重放

先红后绿的步骤见讲义 W5-讲义-2 第二节。
"""

import asyncio

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from p2_research_agent import graph as g


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


BEIJING = call("WeatherQuery", '{"city": "北京"}', "call_a")
SHANGHAI = call("WeatherQuery", '{"city": "上海"}', "call_b")
FINAL = "北京今天晴，12°C。"
USAGE = {"prompt_tokens": 1, "completion_tokens": 1}
QUESTION = "北京今天多少度？"


class Scripted:
    """假的打电话方式：按剧本回放（循环：答完再问还会递卡）"""

    def __init__(self, *replies):
        self.replies, self.count = replies, 0

    async def __call__(self, payload):
        content, calls = self.replies[self.count % len(self.replies)]
        self.count += 1
        return {"choices": [{"finish_reason": "tool_calls" if calls else "stop",
                             "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
                "usage": USAGE}


def one_card_then_answer():
    """第一通递一张卡，第二通回答，循环"""
    return Scripted(("", [BEIJING]), (FINAL, []))


# ---------- 老图不带 checkpointer：S1 行为一寸不变 ----------

def test_build_agent_without_checkpointer_still_works():
    graph = g.build_agent(one_card_then_answer())
    result = asyncio.run(graph.ainvoke({"question": QUESTION}, config={"recursion_limit": 9}))
    assert result["messages"][-1]["content"] == FINAL


def test_graph_events_unchanged():
    """S1 的事件流入口不受影响：不带 checkpointer 时行为和昨天一样"""

    async def listen():
        return [e async for e in g.graph_events(QUESTION, send=one_card_then_answer())]

    events = asyncio.run(listen())
    assert [e["type"] for e in events] == ["step", "observation", "step", "final"]


# ---------- gate 图：interrupt 挂起 / resume 恢复 ----------

def test_gated_run_interrupts_at_the_gate():
    """带 gate 的图跑到人工关卡会挂起：__interrupt__ 非空、step 停在挂起处"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    cfg = {"configurable": {"thread_id": "t1"}, "recursion_limit": 9}
    result = asyncio.run(graph.ainvoke({"question": QUESTION}, config=cfg))
    assert result.get("__interrupt__"), "应该在 human_gate 挂起"
    intr = result["__interrupt__"][0]
    assert intr.value["question"] == "模型查到了，要不要继续？"


def test_gated_run_resumes_with_command():
    """resume=True 恢复：图接着走完，消息链上 gate 的决策进状态"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    cfg = {"configurable": {"thread_id": "t2"}, "recursion_limit": 9}
    asyncio.run(graph.ainvoke({"question": QUESTION}, config=cfg))
    result = asyncio.run(graph.ainvoke(Command(resume=True), config=cfg))
    assert result["messages"][-1]["content"] == FINAL
    assert result.get("approved") is True


def test_resume_does_not_replay_old_events():
    """恢复后旧事件不重放：恢复遍的事件全是新的（step 编号接着数，不从 1 开始）"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    cfg = {"configurable": {"thread_id": "t3"}, "recursion_limit": 9}

    async def two_runs():
        ev1 = [c async for c in graph.astream({"question": QUESTION}, stream_mode="custom", config=cfg)]
        ev2 = [c async for c in graph.astream(Command(resume=True), stream_mode="custom", config=cfg)]
        return ev1, ev2

    ev1, ev2 = asyncio.run(two_runs())
    assert [e.get("step") for e in ev2 if e["type"] == "step"][0] > ev1[-1]["step"]
    assert all(e["step"] > ev1[-1]["step"] for e in ev2)


# ---------- thread_id 隔离 ----------

def test_two_threads_do_not_mix():
    """两个 thread_id 各自一套状态：A 挂着，B 跑自己的，A 恢复时 B 的消息没混进来"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    cfgA = {"configurable": {"thread_id": "A"}, "recursion_limit": 9}
    cfgB = {"configurable": {"thread_id": "B"}, "recursion_limit": 9}
    ra = asyncio.run(graph.ainvoke({"question": "问题A"}, config=cfgA))
    rb = asyncio.run(graph.ainvoke({"question": "问题B"}, config=cfgB))
    assert ra.get("__interrupt__") and rb.get("__interrupt__")
    ra2 = asyncio.run(graph.ainvoke(Command(resume=True), config=cfgA))
    roles = [m["role"] for m in ra2["messages"]]
    assert all(m.get("content") != "问题B" for m in ra2["messages"])


# ---------- 不带 checkpointer 的 gate 图：interrupt 也能用（无恢复） ----------

def test_gated_without_checkpointer_still_interrupts():
    """不存盘也能挂起（但不能跨进程恢复）：__interrupt__ 在"""
    graph = g.build_gated(one_card_then_answer(), None)
    cfg = {"recursion_limit": 9}
    result = asyncio.run(graph.ainvoke({"question": QUESTION}, config=cfg))
    assert result.get("__interrupt__")


# ---------- 状态语义 ----------

def test_step_continues_across_resume():
    """step 是状态字段：跨恢复续数（第一遍到 2，恢复遍从 3 起）"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    cfg = {"configurable": {"thread_id": "t4"}, "recursion_limit": 9}

    async def two():
        ev1 = [c async for c in graph.astream({"question": QUESTION}, stream_mode="custom", config=cfg)]
        r2 = await graph.ainvoke(Command(resume=True), config=cfg)
        return ev1, r2

    ev1, r2 = asyncio.run(two())
    steps1 = [e["step"] for e in ev1 if e["type"] == "step"]
    assert steps1 == [1, 2]
    assert r2["step"] >= 3


def test_checkpoint_requires_thread_id():
    """配了 checkpointer 却不写 thread_id → ValueError（原文可对上）"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    with pytest.raises(ValueError) as ei:
        asyncio.run(graph.ainvoke({"question": QUESTION}, config={"recursion_limit": 9}))
    assert "thread_id" in str(ei.value)


def test_approved_lands_in_state():
    """gate 的决策（resume 的值）写进状态：approved 字段"""
    graph = g.build_gated(one_card_then_answer(), MemorySaver())
    cfg = {"configurable": {"thread_id": "t5"}, "recursion_limit": 9}
    asyncio.run(graph.ainvoke({"question": QUESTION}, config=cfg))
    result = asyncio.run(graph.ainvoke(Command(resume=True), config=cfg))
    assert result["approved"] is True


# ---------- SqliteSaver：跨进程恢复（真杀进程，用子进程模拟） ----------

def test_kill_process_and_resume_from_sqlite(tmp_path):
    """核心验收：第一遍跑到 gate 退出（模拟崩溃），第二遍新图从盘上的检查点恢复。
    用子进程跑第一遍，本进程恢复——模拟「杀进程后重启」。"""
    import subprocess
    import sys
    db = str(tmp_path / "checkpoint.sqlite")
    # 子进程：跑到 gate 挂起后自然退出（把 DB 留在盘上）
    code = (
        "import asyncio\n"
        "from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver\n"
        "from langgraph.types import Command\n"
        "from p2_research_agent import graph as g\n"
        "CARD = {'id': 'call_a', 'type': 'function', 'function': {'name': 'WeatherQuery', 'arguments': '{\\\"city\\\": \\\"北京\\\"}'}}\n"
        "FINAL = '北京今天晴，12°C。'\n"
        "class Scripted:\n"
        "    def __init__(self, *replies):\n"
        "        self.replies, self.count = replies, 0\n"
        "    async def __call__(self, payload):\n"
        "        content, calls = self.replies[self.count % len(self.replies)]\n"
        "        self.count += 1\n"
        "        return {'choices': [{'finish_reason': 'tool_calls' if calls else 'stop',\n"
        "                             'message': {'role': 'assistant', 'content': content, 'tool_calls': calls}}],\n"
        "                'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}\n"
        "async def main():\n"
        f"    async with AsyncSqliteSaver.from_conn_string({db!r}) as saver:\n"
        "        graph = g.build_gated(Scripted(('', [CARD]), (FINAL, [])), saver)\n"
        "        r = await graph.ainvoke({'question': 'q'}, config={'configurable': {'thread_id': 'k1'}, 'recursion_limit': 9})\n"
        "        print('interrupted:', bool(r.get('__interrupt__')))\n"
        "asyncio.run(main())\n"
    )
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=".",
                       env={"PATH": "/usr/bin:/bin", "PYTHONPATH": "src"})
    assert "interrupted: True" in p.stdout, (p.stdout, p.stderr)
    # 本进程：从盘上恢复
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    async def resume():
        async with AsyncSqliteSaver.from_conn_string(db) as saver:
            graph = g.build_gated(one_card_then_answer(), saver)
            return await graph.ainvoke(Command(resume=True),
                                       config={"configurable": {"thread_id": "k1"}, "recursion_limit": 9})

    result = asyncio.run(resume())
    assert result["messages"][-1]["content"] == FINAL
    assert result.get("approved") is True
