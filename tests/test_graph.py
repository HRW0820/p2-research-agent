"""W5-S1 规格：p2_research_agent.graph —— FC 循环的 LangGraph 版（11 条，没有一条花过钱）。

要做什么：
1. AgentState：messages 带 merge reducer（Annotated）、step 普通字段、question 入参
2. ask_model 节点：一次调用 = M1 循环的一轮（llm.chat → 没卡直接 assistant 收尾；有卡 gather 执行、追加消息）
3. more_to_do 条件边：最后一条是 assistant 且没有 tool_calls → END，否则回 ask_model
4. build_agent(send, ...)：组装图，send 可注入假模型
5. graph_events：async 生成器，把图的 custom 流转成 M1 事件形状

先红后绿的步骤见讲义 W5-讲义-1 第二节。
"""

import asyncio

import pytest

from p2_research_agent import graph as g


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


BEIJING = call("WeatherQuery", '{"city": "北京"}', "call_a")
SHANGHAI = call("WeatherQuery", '{"city": "上海"}', "call_b")
DIFF = call("CalcQuery", '{"expression": "20-12"}', "call_c")
FINAL = "北京和上海今天的气温相差 8 度。"
USAGE = {"prompt_tokens": 1, "completion_tokens": 1}
QUESTION = "北京和上海今天的气温相差多少度？"


class Scripted:
    """假的打电话方式：按剧本回放，回执形状和 llm.chat 收到的一样"""

    def __init__(self, *replies):
        self.replies, self.count = replies, 0

    async def __call__(self, payload):
        content, calls = self.replies[self.count]
        self.count += 1
        return {"choices": [{"finish_reason": "tool_calls" if calls else "stop",
                             "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
                "usage": USAGE}


def two_rounds():
    """第一轮两张天气卡，第二轮回答"""
    return Scripted(("", [BEIJING, SHANGHAI]), (FINAL, []))


def three_rounds():
    return Scripted(("", [BEIJING, SHANGHAI]), ("", [DIFF]), (FINAL, []))


def collect(question=QUESTION, send=None, **options):
    """把 graph_events 吐出的每一条收进列表"""

    async def listen():
        return [event async for event in g.graph_events(question, send=send or two_rounds(), **options)]

    return asyncio.run(listen())


# ---------- 状态与图的组装 ----------

def test_build_agent_compiles():
    graph = g.build_agent(two_rounds())
    assert graph is not None


def test_state_messages_merge():
    """reducer：两次节点返回的 messages 会拼接，不是覆盖"""
    state = {"messages": [{"role": "user", "content": "hi"}]}
    merged = g.merge(state["messages"], [{"role": "assistant", "content": "ok"}])
    assert len(merged) == 2


# ---------- 事件形状（和 M1 的 react_events 一致） ----------

def test_event_sequence_two_rounds():
    events = collect()
    assert [e["type"] for e in events] == ["step", "observation", "observation", "step", "final"]


def test_event_step_numbers():
    events = collect(send=three_rounds())
    assert [e["step"] for e in events if e["type"] == "step"] == [1, 2, 3]


def test_observation_texts():
    events = collect()
    obs = [e for e in events if e["type"] == "observation"]
    assert [e["text"] for e in obs] == ["北京今天晴，12°C", "上海今天晴，20°C"]


def test_final_event_has_text():
    events = collect()
    assert events[-1]["text"] == FINAL


# ---------- 消息链对账（图里的 messages 长对了吗） ----------

def test_graph_messages_after_run():
    """跑完一遍，状态里 6 条消息：user / assistant(卡) / tool / tool / assistant(答案)……不对，两轮剧本是 5 条"""
    graph = g.build_agent(two_rounds())
    result = asyncio.run(graph.ainvoke({"question": QUESTION}))
    roles = [m["role"] for m in result["messages"]]
    assert roles == ["assistant", "tool", "tool", "assistant"]     # user 消息在节点里造、没进状态：reducer 只拼节点 return 的
    assert result["messages"][0]["tool_calls"][0]["id"] == "call_a"
    assert result["messages"][-1]["content"] == FINAL


def test_merge_is_append_not_overwrite():
    """坑 A 的教学证据（规格版）：reducer 的拼接语义。无 reducer 的覆盖死循环在观察点 1 的脚本里演示
    （同一个 StateGraph 里同名 channel 不能有两种类型，造第二张图会 ValueError）"""
    left = [{"role": "user", "content": "hi"}]
    right = [{"role": "assistant", "content": "ok"}]
    assert g.merge(left, right) == left + right
    assert g.merge(g.merge(left, right), [{"role": "tool", "content": "x"}])[0] == left[0]  # 旧的丢不掉


def test_recursion_limit_is_the_fuse():
    """坑 B 的教学证据：无限递卡 + recursion_limit=3 → GraphRecursionError（MAX_STEPS 的图版）"""
    graph = g.build_agent(Scripted(*([("", [BEIJING])] * 20)))
    from langgraph.errors import GraphRecursionError
    with pytest.raises(GraphRecursionError):
        asyncio.run(graph.ainvoke({"question": QUESTION}, config={"recursion_limit": 3}))


# ---------- graph_events 的 send 注入 ----------

def test_same_graph_second_run_needs_new_script():
    """坑 C 的教学证据：Scripted 有状态，第二遍要新造（这条测试演示它，然后造新的）"""
    graph = g.build_agent(two_rounds())
    r1 = asyncio.run(graph.ainvoke({"question": QUESTION}))
    assert r1["messages"][-1]["content"] == FINAL
    graph2 = g.build_agent(two_rounds())
    r2 = asyncio.run(graph2.ainvoke({"question": QUESTION}))
    assert r2["messages"][-1]["content"] == FINAL
