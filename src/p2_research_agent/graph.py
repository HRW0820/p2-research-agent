"""FC 循环的 LangGraph 版：一个节点自环。一轮 = 问模型一次 + 并行执行它递的卡。
M1 的 react_events 在这里变成三样东西：状态（messages 带 reducer）、节点（ask_model）、条件边（more_to_do）。
事件（step/observation/final）用 get_stream_writer 推，graph_events 把它们转成和 M1 一样的形状。"""
import asyncio
from typing import Annotated, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from p2_research_agent import llm
from p2_research_agent.calling import tool_spec
from p2_research_agent.fc_loop import execute

MAX_STEPS = 9                    # 图的保险丝：recursion_limit 的默认 10007 太宽，跑满它会打 10007 通电话

def merge(left: list, right: list) -> list:
    """messages 的拼接规则：新消息接在旧消息后面，不是覆盖"""
    return left + right


class AgentState(TypedDict, total=False):
    """进图带 question；跑起来后 messages 和 step 由节点更新"""
    messages: Annotated[list, merge]     # 带 reducer：节点 return 的列表拼到原有列表后面
    question: str
    step: int                            # 普通字段：每轮覆盖，轮数自己数

class GatedState(AgentState, total=False):
    """带人工关卡的图的状态：多一栏「关卡给了什么答案」"""
    approved: bool

async def human_gate(state: GatedState) -> dict:
    """人工关卡：interrupt 把图挂起，等外面 Command(resume=...) 递答案进来。答案写进 approved"""
    answer = interrupt({"question": "模型查到了，要不要继续？", "step": state.get("step")})
    return {"approved": answer}

_TOOLS = []
_SEND = {"send": llm.post}


async def ask_model(state: AgentState) -> dict:
    """一个节点 = M1 循环的一轮：问模型 → 没卡收尾 / 有卡并行执行后递回"""
    messages = state.get("messages") or [{"role": "user", "content": state["question"]}]
    step = state.get("step", 0) + 1
    writer = get_stream_writer()
    content, usage, _, calls = await llm.chat(messages, tools=[tool_spec(m) for m in _TOOLS], send=_SEND["send"])
    writer({"type": "step", "step": step, "text": content})
    if not calls:                        # 没递卡：这段话就是最终回答
        writer({"type": "final", "step": step, "text": content})
        return {"messages": [{"role": "assistant", "content": content}], "step": step}
    results = await asyncio.gather(*(execute(c, _TOOLS) for c in calls))   # W1 的 gather 原样
    new_messages = [{"role": "assistant", "content": content, "tool_calls": calls}]
    for (name, obs), c in zip(results, calls):
        writer({"type": "observation", "step": step, "tool": name, "text": obs})
        new_messages.append({"role": "tool", "tool_call_id": c["id"], "content": obs})
    return {"messages": new_messages, "step": step}

def more_to_do(state: AgentState) -> str:
    """条件边：最后一条是不带卡的 assistant 就收工，否则再问一轮"""
    last = state["messages"][-1]
    if last.get("role") == "assistant" and not last.get("tool_calls"):
        return END
    return "ask_model"

def build_agent(send, models=None, checkpointer=None):
    """组装图。send 是打电话方式（测试注入假的）；models 是工具表格（默认天气/人口/计算器）；
    checkpointer 默认 None（不存盘，S1 行为）；给了就按 thread_id 存盘/恢复"""
    from p2_research_agent.tools import CalcQuery, PopulationQuery, WeatherQuery
    global _TOOLS, _SEND
    _TOOLS = models or [WeatherQuery, PopulationQuery, CalcQuery]
    _SEND["send"] = send
    g = StateGraph(AgentState)
    g.add_node("ask_model", ask_model)
    g.add_edge(START, "ask_model")
    g.add_conditional_edges("ask_model", more_to_do, {"ask_model": "ask_model", END: END})
    return g.compile(checkpointer=checkpointer)

def build_gated(send, checkpointer, models=None):
    """带人工关卡的图：ask_model 收工后不直接 END，先过 human_gate（interrupt 挂起）；
    gate 说继续（resume=True）就回 ask_model 再干，图在下一轮收工时仍会再过一次 gate。"""
    from p2_research_agent.tools import CalcQuery, PopulationQuery, WeatherQuery
    global _TOOLS, _SEND
    _TOOLS = models or [WeatherQuery, PopulationQuery, CalcQuery]
    _SEND["send"] = send
    g = StateGraph(GatedState)
    g.add_node("ask_model", ask_model)
    g.add_node("human_gate", human_gate)
    g.add_edge(START, "ask_model")
    g.add_conditional_edges("ask_model", more_to_do, {"ask_model": "ask_model", END: "human_gate"})
    g.add_edge("human_gate", "ask_model")
    return g.compile(checkpointer=checkpointer)

async def graph_events(question: str, *, send=llm.post, models=None, max_steps: int = MAX_STEPS):
    """把图跑起来，吐出和 M1 react_events 一样形状的事件流"""
    graph = build_agent(send, models)
    config = {"recursion_limit": max_steps + 1}
    async for chunk in graph.astream({"question": question}, stream_mode="custom", config=config):
        yield chunk
