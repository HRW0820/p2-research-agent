"""P2 搬运版：/ask 接 FC 循环（W4-S4 起）。文本协议 A 段（react_loop 对照组）留在 M1 仓库，不搬。

B 段测的是：POST /ask 的 SSE 协议、事件序列、账单、422 校验、流式逐条到、保险丝。
替身是 FC 的 send（Scripted），假模型按剧本回放，没有一条测试花钱。
"""


import asyncio
import json
import time

import pytest
from fastapi.testclient import TestClient

from p2_research_agent.app import app

QUESTION = "北京和上海今天的气温相差多少度？"

TEST_KEY = "test-key"
GOOD_HEADERS = {"X-API-Key": TEST_KEY}

USAGE = {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_cache_hit_tokens": 0}


def call(name, arguments, id="call_1"):
    """模型递回来的一次调用，长 API 回执里的样子"""
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


BJ = call("WeatherQuery", '{"city": "北京"}', "call_a")
SH = call("WeatherQuery", '{"city": "上海"}', "call_b")


class Scripted:
    """假的打电话方式（W4-S4 起 /ask 接 FC 循环，替身是 send）：按剧本回放，每条 (模型说的话, tool_calls, 用量)"""

    def __init__(self, *replies, delay=0.0):
        self.replies, self.count, self.delay = replies, 0, delay

    async def __call__(self, payload):
        content, calls, usage = self.replies[self.count]
        self.count += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        return {"choices": [{"finish_reason": "tool_calls" if calls else "stop",
                             "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
                "usage": usage}


def two_rounds(delay=0.0):
    """第一轮递两张天气卡，第二轮回答"""
    return Scripted(("", [BJ, SH], USAGE), ("北京和上海今天的气温相差 8 度。", [], USAGE), delay=delay)


async def replay(payload):
    """回一条"还要查北京"的回执：保险丝测试用。send 要能 await，所以是 async"""
    return {"choices": [{"finish_reason": "tool_calls",
                         "message": {"role": "assistant", "content": "", "tool_calls": [BJ]}}],
            "usage": USAGE}


@pytest.fixture(autouse=True)
def fixed_api_key(monkeypatch):
    monkeypatch.setenv("P2_API_KEY", TEST_KEY)

@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def scripted_model(monkeypatch):
    """/ask 默认打真电话。测试里把它换成按剧本回放的假模型"""
    import p2_research_agent.app as api

    monkeypatch.setattr(api, "call_model", two_rounds())


def parse_events(text: str) -> list[dict]:
    """把 SSE 响应体切成一条条事件。标准 SSE：事件之间用一个空行隔开。"""
    return [json.loads(line[len("data: "):])
            for line in text.split("\n\n") if line.startswith("data: ")]


def drain(agen) -> list:
    """用 async for 把一个异步生成器吐出的东西一条条收成列表"""
    async def consume():
        items = []
        async for item in agen:
            items.append(item)
        return items
    return asyncio.run(consume())




# ---------- /ask 的协议（两轮 6 条事件，done 多带一本账） ----------

def test_ask_headers(client):
    r = client.post("/ask", json={"question": QUESTION}, headers=GOOD_HEADERS)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"


def test_ask_event_sequence(client):
    events = parse_events(client.post("/ask", json={"question": QUESTION}, headers=GOOD_HEADERS).text)
    assert [e["type"] for e in events] == ["step", "observation", "observation", "step", "final", "done"]
    assert events[-1]["type"] == "done" and events[-1]["bill"]["calls"] == 2


def test_ask_events_match_loop(client):
    """线上推的每一条，和 FC 循环内部记的逐条相等"""
    import p2_research_agent.app as api
    from p2_research_agent import fc_loop
    events = parse_events(client.post("/ask", json={"question": QUESTION}, headers=GOOD_HEADERS).text)
    assert events[:-1] == drain(fc_loop.react_events(QUESTION, api.FC_TOOLS, send=two_rounds()))
    assert events[-2]["text"] == "北京和上海今天的气温相差 8 度。"


def test_ask_rejects_bad_request(client):
    blank = client.post("/ask", json={"question": "   "}, headers=GOOD_HEADERS)
    assert blank.status_code == 422 and "message" in blank.json()
    extra = client.post("/ask", json={"question": QUESTION, "delay": 0}, headers=GOOD_HEADERS)
    assert extra.status_code == 422
    missing = client.post("/ask", json={}, headers=GOOD_HEADERS)
    assert missing.status_code == 422


def test_ask_stream_is_progressive(client, monkeypatch):
    """流式的灵魂：事件要一条条到，不能攒成一坨。
    假模型每通电话睡 0.1 秒：共 6 条，第 1 条 0.1 秒就到，第 2 通电话 0.2 秒才回"""
    import p2_research_agent.app as api
    monkeypatch.setattr(api, "call_model", two_rounds(delay=0.1))
    stamps = []
    t0 = time.perf_counter()
    with client.stream("POST", "/ask", json={"question": QUESTION}, headers=GOOD_HEADERS) as r:
        for line in r.iter_lines():
            if line.startswith("data: "):
                stamps.append(time.perf_counter() - t0)
    assert len(stamps) == 6
    assert stamps[0] < 0.25
    assert stamps[-1] - stamps[0] >= 0.08


def test_ask_fuse_still_ends_with_done():
    """保险丝烧了（模型一直递卡）：流里最后是一条 [强制终止] 的 final，后面必须有 done 收尾"""
    from p2_research_agent.app import ask_stream     # W4-S4 以前出生的，放函数里 import 和以前保持一致
    from p2_research_agent import budget, llm

    ledger = budget.Budget(price=llm.PRICE)    # W4-S5：/ask 会按进门时刻取价目表；这条只管保险丝，价目表写死成空闲价
    events = parse_events("".join(drain(ask_stream(QUESTION, brain=replay, budget=ledger))))
    assert [e["type"] for e in events] == ["step", "observation"] * 8 + ["final", "done"]
    assert events[-2]["text"].startswith("[强制终止]")
