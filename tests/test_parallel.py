"""W4-S3 规格：并行工具调用 —— 模型一轮递几张卡，这几张卡同时执行（10 条，没有一条花过钱）。

要做什么：
1. calling.run_io：和 run 查同一本账本，只是先等 latency 秒，装成一次网络请求
2. fc_loop.execute：改成 async 函数，执行那一步换成 await run_io；三种错照旧不往外抛
3. react_events：一轮里的几张卡用 asyncio.gather 同时执行，结果按卡的顺序递回去；一张卡出错不连累别的

先红后绿的步骤见讲义 W4-讲义-3 第二节。
"""

import asyncio
import json
import time

from p2_research_agent import calling, fc_loop
from p2_research_agent.tools import CalcQuery, PopulationQuery, WeatherQuery

TOOLS = [WeatherQuery, CalcQuery, PopulationQuery]
FINAL = "三地今天都是晴天。"


def call(name, arguments, id="call_1"):
    """模型递回来的一次调用，长 API 回执里的样子"""
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


BEIJING = call("WeatherQuery", '{"city": "北京"}', "call_a")
SHANGHAI = call("WeatherQuery", '{"city": "上海"}', "call_b")
GUANGZHOU = call("WeatherQuery", '{"city": "广州"}', "call_c")
DIFF = call("CalcQuery", '{"expression": "20-12"}', "call_d")


class FakeSend:
    """按顺序回放假回复。每条回复是 (模型说的话, tool_calls)"""

    def __init__(self, *replies):
        self.replies, self.payloads = replies, []

    async def __call__(self, payload):
        self.payloads.append(payload)
        content, tool_calls = self.replies[len(self.payloads) - 1]
        message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
        return {"choices": [{"finish_reason": "tool_calls" if tool_calls else "stop", "message": message}],
                "usage": {}}


def listen(fake, **options):
    """跑一遍循环，把它吐出的每一条收进列表"""

    async def run():
        return [event async for event in fc_loop.react_events("三地天气", TOOLS, send=fake, **options)]

    return asyncio.run(run())


def timed(fake, **options):
    start = time.perf_counter()
    listen(fake, **options)
    return time.perf_counter() - start


# ---------- calling.run_io：会等的账本 ----------

def test_run_io_reads_the_same_ledger_as_run():
    assert asyncio.run(calling.run_io(WeatherQuery(city="上海"), 0)) == "上海今天晴，20°C"
    assert asyncio.run(calling.run_io(PopulationQuery(city="深圳"), 0)) == "未知城市：深圳"


def test_run_io_waits_as_long_as_asked():
    start = time.perf_counter()
    asyncio.run(calling.run_io(WeatherQuery(city="上海"), 0.2))
    assert time.perf_counter() - start >= 0.2


# ---------- fc_loop.execute：一张卡，要 await ----------

def test_execute_is_awaited_and_returns_the_same_pair():
    assert asyncio.run(fc_loop.execute(DIFF, TOOLS)) == ("CalcQuery", "8")
    assert asyncio.run(fc_loop.execute(BEIJING, TOOLS)) == ("WeatherQuery", "北京今天晴，12°C")


def test_execute_still_turns_errors_into_messages():
    name, text = asyncio.run(fc_loop.execute(call("WeatherQuery", '{"city": ""}'), TOOLS))
    assert name == "WeatherQuery" and json.loads(text)["error"] == "bad_arguments"
    name, text = asyncio.run(fc_loop.execute(call("CalcQuery", '{"expression": "5/0"}'), TOOLS))
    assert json.loads(text)["error"] == "division_by_zero"


# ---------- react_events：一轮里的几张卡同时开工 ----------

def test_three_cards_take_one_latency_not_three():
    assert timed(FakeSend(("", [BEIJING, SHANGHAI, GUANGZHOU]), (FINAL, [])), latency=0.2) < 0.5     # 挨个执行要 0.6 秒


def test_latency_reaches_the_tool():
    assert timed(FakeSend(("", [BEIJING]), (FINAL, [])), latency=0.2) >= 0.2


def test_all_cards_are_in_flight_at_the_same_time(monkeypatch):
    real, in_flight, peak = fc_loop.run_io, [0], [0]

    async def spy(query, latency):
        in_flight[0] += 1
        peak[0] = max(peak[0], in_flight[0])       # 此刻有几个工具在等
        result = await real(query, latency)        # 真的等：run_io 里有没有让出控制权，这里才看得出来
        in_flight[0] -= 1
        return result

    monkeypatch.setattr(fc_loop, "run_io", spy)
    listen(FakeSend(("", [BEIJING, SHANGHAI, GUANGZHOU]), (FINAL, [])), latency=0.1)
    assert peak[0] == 3                            # 挨个执行的话最多只有 1


def test_observations_come_in_card_order():
    events = listen(FakeSend(("", [GUANGZHOU, BEIJING, SHANGHAI]), (FINAL, [])), latency=0.1)
    observed = [e for e in events if e["type"] == "observation"]
    assert [e["text"] for e in observed] == ["广州今天晴，25°C", "北京今天晴，12°C", "上海今天晴，20°C"]
    assert [e["step"] for e in observed] == [1, 1, 1]


def test_each_result_goes_back_with_its_own_card_id():
    fake = FakeSend(("", [BEIJING, SHANGHAI, GUANGZHOU]), (FINAL, []))
    listen(fake, latency=0.1)
    fed_back = fake.payloads[1]["messages"][2:]
    assert [(m["tool_call_id"], m["content"]) for m in fed_back] == [
        ("call_a", "北京今天晴，12°C"), ("call_b", "上海今天晴，20°C"), ("call_c", "广州今天晴，25°C")]


def test_one_bad_card_does_not_stop_the_others():
    bad = call("WeatherQuery", '{"city": "北京", "unit": "开尔文"}', "call_x")
    events = listen(FakeSend(("", [bad, SHANGHAI, GUANGZHOU]), (FINAL, [])))
    observed = [e for e in events if e["type"] == "observation"]
    assert json.loads(observed[0]["text"])["error"] == "bad_arguments"
    assert [e["text"] for e in observed[1:]] == ["上海今天晴，20°C", "广州今天晴，25°C"]
    assert events[-1] == {"type": "final", "step": 2, "text": FINAL}
