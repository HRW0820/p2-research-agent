"""W4-S4 规格：/ask 接到 FC 循环上，合成 M1（9 条，没有一条花过钱）。

要做什么：
1. app.py 里 /ask 不再接文本协议的 react_loop + mock_llm，接 fc_loop.react_events，工具是 W4 的三张表格，
   打电话的方式默认是真的 llm.post（测试换成按剧本回放的假模型）
2. 每条流一本新账（W3 的 Budget）：done 事件带上账单；钱超了不再打电话，用账单代替答案

先红后绿的步骤见 W4 讲义 4。
"""

import asyncio
import json

import pytest
from fastapi.testclient import TestClient

from p2_research_agent import app as api
from p2_research_agent import budget
from p2_research_agent import llm
from p2_research_agent.tools import CalcQuery, PopulationQuery, WeatherQuery

QUESTION = "北京和上海今天的气温相差多少度？"
FINAL = "北京和上海今天的气温相差 8 度。"
USAGE = {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_cache_hit_tokens": 0}
TEST_KEY = "test-key"
GOOD_HEADERS = {"X-API-Key": TEST_KEY}


def call(name, arguments, id="call_1"):
    """模型递回来的一次调用，长 API 回执里的样子"""
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


BEIJING = call("WeatherQuery", '{"city": "北京"}', "call_a")
SHANGHAI = call("WeatherQuery", '{"city": "上海"}', "call_b")
BAD_UNIT = call("WeatherQuery", '{"city": "北京", "unit": "开尔文"}', "call_a")


class Scripted:
    """假的打电话方式：按顺序回放，每条是 (模型说的话, tool_calls, 用量)。回完再问就 IndexError"""

    def __init__(self, *replies):
        self.replies, self.count = replies, 0

    async def __call__(self, payload):
        content, calls, usage = self.replies[self.count]
        self.count += 1
        return {"choices": [{"finish_reason": "tool_calls" if calls else "stop",
                             "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
                "usage": usage}


def two_rounds():
    """第一轮递两张天气卡，第二轮回答"""
    return Scripted(("", [BEIJING, SHANGHAI], USAGE), (FINAL, [], USAGE))


def drain(agen) -> list:
    """把异步生成器吐出的东西收成列表"""
    async def consume():
        return [item async for item in agen]
    return asyncio.run(consume())


def parse_events(chunks) -> list[dict]:
    """把 ask_stream 吐出的 SSE 片段切成一条条事件"""
    return [json.loads(line[len("data: "):]) for chunk in chunks for line in chunk.split("\n\n") if line.startswith("data: ")]


@pytest.fixture
def client():
    return TestClient(api.app)


@pytest.fixture(autouse=True)
def no_real_calls(monkeypatch):
    """每条测试都不许打真电话：默认模型换成剧本，key 固定。测试自己递 brain 的照旧"""
    monkeypatch.setattr(api, "call_model", two_rounds())
    monkeypatch.setenv("P2_API_KEY", TEST_KEY)


# ---------- ask_stream：接的是 FC 循环 ----------

def test_ask_stream_wraps_every_fc_loop_event():
    """流里的每一条，和 fc_loop.react_events 吐的逐条相等，外面多包一层 sse"""
    from p2_research_agent import fc_loop
    chunks = drain(api.ask_stream(QUESTION, brain=two_rounds()))
    assert [c[:-2] for c in chunks[:-1]] == [api.sse(e)[:-2] for e in
                                            drain(fc_loop.react_events(QUESTION, api.FC_TOOLS, send=two_rounds()))]


def test_observations_carry_the_tool_name():
    """FC 版的事件比文本协议多一样：observation 带 tool，前端知道是哪个工具在干活"""
    events = parse_events(drain(api.ask_stream(QUESTION, brain=two_rounds())))
    assert [(e["type"], e.get("tool")) for e in events] == [
        ("step", None), ("observation", "WeatherQuery"), ("observation", "WeatherQuery"), ("step", None),
        ("final", None), ("done", None)]
    assert events[1]["text"] == "北京今天晴，12°C" and events[2]["text"] == "上海今天晴，20°C"


def test_default_model_is_the_real_one(monkeypatch):
    """M1 的默认就是真模型：不递 brain 时打的是 llm.post（先把 autouse 换上的假模型撤掉再看）"""
    monkeypatch.undo()
    assert api.call_model is llm.post


def test_ask_tools_are_the_three_forms():
    """/ask 的工具箱 = W4 重写过的三张表格，顺序固定"""
    assert api.FC_TOOLS == [WeatherQuery, PopulationQuery, CalcQuery]


# ---------- 每条流一本账 ----------

def test_done_carries_the_bill():
    """done 不再是空壳：带 calls、token、花了多少元。价目表写死成空闲价：分时计价见 test_polish.py"""
    ledger = budget.Budget(price=llm.PRICE)
    done = parse_events(drain(api.ask_stream(QUESTION, brain=two_rounds(), budget=ledger)))[-1]
    assert done["type"] == "done"
    assert done["bill"] == {"calls": 2, "prompt_tokens": 2000, "completion_tokens": 100,
                            "spent": round(budget.llm.cost(USAGE) * 2, 6)}


def test_each_stream_gets_a_fresh_ledger():
    """两个客人各问一次：账各记各的，不会第二个人替第一个人付钱"""
    first = parse_events(drain(api.ask_stream(QUESTION, brain=two_rounds())))[-1]["bill"]
    second = parse_events(drain(api.ask_stream(QUESTION, brain=two_rounds())))[-1]["bill"]
    assert first == second and first["calls"] == 2


def test_blown_budget_stops_the_stream_and_still_bills():
    """上限 0 元：第一通电话打完就超了。模型递了卡也不再执行，用账单代替答案，done 照旧有"""
    model = two_rounds()
    events = parse_events(drain(api.ask_stream(QUESTION, brain=model, budget=budget.Budget(limit_yuan=0))))
    assert [e["type"] for e in events] == ["step", "final", "done"]
    assert events[-2]["text"].startswith("[预算用完]") and "0 元" in events[-2]["text"]
    assert events[-1]["bill"]["calls"] == 1
    assert model.count == 1                                   # 没有第二通电话


# ---------- 走 HTTP ----------

def test_ask_endpoint_streams_the_fc_events(client):
    """/ask 走一遍：事件顺序、账单、响应头都对"""
    r = client.post("/ask", json={"question": QUESTION}, headers=GOOD_HEADERS)
    assert r.status_code == 200 and r.headers["cache-control"] == "no-cache"
    events = parse_events([r.text])
    assert [e["type"] for e in events] == ["step", "observation", "observation", "step", "final", "done"]
    assert events[-2]["text"] == FINAL and events[-1]["bill"]["calls"] == 2


def test_bad_card_is_fed_back_and_model_recovers():
    """M1 验收要的轨迹：工具调用失败 → 模型自纠错 → 任务成功，在流里看得见"""
    model = Scripted(("", [BAD_UNIT, SHANGHAI], USAGE), ("", [BEIJING], USAGE), (FINAL, [], USAGE))
    events = parse_events(drain(api.ask_stream(QUESTION, brain=model)))
    observations = [e for e in events if e["type"] == "observation"]
    assert json.loads(observations[0]["text"])["error"] == "bad_arguments"
    assert observations[1]["text"] == "上海今天晴，20°C"
    assert observations[2]["text"] == "北京今天晴，12°C"
    assert events[-2] == {"type": "final", "step": 3, "text": FINAL}
    assert events[-1]["bill"]["calls"] == 3
