"""W4-S2 规格：错误恢复 —— 工具出的任何错都变成一段同格式的错误消息递回给模型（10 条，没有一条花过钱）。

要做什么：
1. errors：ToolError（工具自己发现干不了时抛的错）和 error_message（把"哪一类错、错在哪、怎么改"写成一段 JSON）
2. tools.calculate：只管算、出错就抛；run_calculator 改成它的包装，给 HTTP 接口用的那一半约定不变
3. fc_loop.execute：卡填错、工具出错、没想到的异常，三样都不往外抛，各包成一段错误消息
4. react_events：错误消息当工具结果递回去，循环接着走

先红后绿的步骤见讲义 W4-讲义-2 第二节。
"""

import asyncio
import json

import pytest
from pydantic import ValidationError

from p2_research_agent import calling, errors, fc_loop, tools
from p2_research_agent.tools import CalcQuery, PopulationQuery, TripQuery, WeatherQuery

TOOLS = [WeatherQuery, CalcQuery, PopulationQuery]
FINAL = "算不出来。"


def call(name, arguments, id="call_1"):
    """模型递回来的一次调用，长 API 回执里的样子"""
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def unpack(text):
    """错误消息是一段 JSON：拆开看，顺手断言只有这三样"""
    data = json.loads(text)
    assert set(data) == {"error", "message", "hint"}
    return data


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


def listen(fake):
    """把循环吐出的每一条收进列表"""

    async def run():
        return [event async for event in fc_loop.react_events("北京今天多少度", TOOLS, send=fake)]

    return asyncio.run(run())


# ---------- errors：错误消息的格式 ----------

def test_error_message_is_json_with_three_keys():
    text = errors.error_message("bad_arguments", "city: 城市名不能为空白", "照参数说明重新填一次")
    assert unpack(text) == {"error": "bad_arguments", "message": "city: 城市名不能为空白", "hint": "照参数说明重新填一次"}
    assert "城市名" in text                                  # 中文原样在里面，没变成 \uXXXX


def test_tool_error_keeps_kind_and_hint():
    with pytest.raises(errors.ToolError) as exc:
        raise errors.ToolError("division_by_zero", "算式里有除以 0", "告诉客人 0 不能当除数")
    assert exc.value.kind == "division_by_zero"
    assert exc.value.message == str(exc.value) == "算式里有除以 0"
    assert exc.value.hint == "告诉客人 0 不能当除数"


# ---------- tools.calculate：会抛异常的那一半 ----------

def test_calculate_returns_the_result_as_text():
    assert tools.calculate("20 - 12") == "8"
    assert tools.calculate("2 * (3 + 4)") == "14"
    assert tools.calculate("3.5 + 1.5") == "5.0"


def test_calculate_raises_tool_error_on_division_by_zero():
    with pytest.raises(errors.ToolError) as exc:
        tools.calculate("5/0")
    assert exc.value.kind == "division_by_zero"
    assert "0" in exc.value.message and "0" in exc.value.hint


def test_calculate_does_not_swallow_validation_errors():
    with pytest.raises(ValidationError):
        tools.calculate("import os")
    assert tools.run_calculator("import os").startswith("参数校验失败")     # 包装那一半：错误当数据，W1 的约定没变
    assert tools.run_calculator("5/0").startswith("工具执行失败")
    assert calling.run(CalcQuery(expression="20 - 12")) == "8"


# ---------- fc_loop.execute：三种错，三种都不抛 ----------

def test_execute_bad_arguments_come_back_as_an_error_message():
    name, text = asyncio.run(fc_loop.execute(call("WeatherQuery", '{"city": ""}'), TOOLS))
    assert name == "WeatherQuery"
    assert unpack(text)["error"] == "bad_arguments"
    assert "城市名不能为空白" in text          # 错在哪
    assert unpack(text)["hint"]               # 怎么改


def test_execute_tool_error_keeps_its_own_kind_and_hint():
    name, text = asyncio.run(fc_loop.execute(call("CalcQuery", '{"expression": "5/0"}'), TOOLS))
    assert name == "CalcQuery"
    assert unpack(text) == {"error": "division_by_zero", "message": "算式里有除以 0",
                            "hint": "算不成。告诉客人 0 不能当除数，不要编一个结果"}


def test_execute_unexpected_crash_is_caught_too():
    card = call("TripQuery", '{"origin": "北京", "destination": "上海", "date_range": {"start": "11-30", "end": "11-30"}}')
    name, text = asyncio.run(fc_loop.execute(card, TOOLS + [TripQuery]))     # 过得了安检，但 calling.run 不认这张表
    assert name == "TripQuery"
    assert unpack(text)["error"] == "tool_crashed"
    assert unpack(text)["message"].startswith("AttributeError")


# ---------- react_events：错误递回去，循环接着走 ----------

def test_bad_card_then_good_card_is_the_full_trajectory():
    bad = call("WeatherQuery", '{"city": "北京", "unit": "开尔文"}', "call_x")
    good = call("WeatherQuery", '{"city": "北京"}', "call_y")
    fake = FakeSend(("", [bad]), ("", [good]), (FINAL, []))
    events = listen(fake)
    assert [e["type"] for e in events] == ["step", "observation", "step", "observation", "step", "final"]
    assert unpack(events[1]["text"])["error"] == "bad_arguments"
    assert events[3] == {"type": "observation", "step": 2, "tool": "WeatherQuery", "text": "北京今天晴，12°C"}
    assert events[-1]["text"] == FINAL
    fed_back = fake.payloads[1]["messages"][2]             # 第 2 通电话里，模型看到的那条错误消息
    assert fed_back == {"role": "tool", "tool_call_id": "call_x", "content": events[1]["text"]}


def test_a_crashing_tool_does_not_end_the_loop():
    fake = FakeSend(("", [call("CalcQuery", '{"expression": "5/0"}')]), (FINAL, []))
    events = listen(fake)
    assert unpack(events[1]["text"])["error"] == "division_by_zero"
    assert events[-1] == {"type": "final", "step": 2, "text": FINAL}
    assert len(fake.payloads) == 2                          # 出了错，第二通电话照常打
