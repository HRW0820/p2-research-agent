"""W4-S5 规格：M1 打磨 —— 分时计价 + 说明书瘦身（11 条，没有一条花过钱）。

要做什么：
1. llm.is_peak(now)：这一刻是不是 DeepSeek 的高峰时段（北京时间周一到周五 9–12 点、14–18 点；周末全天不是）。
   钟从参数递进来，不传才看现在——测试里把钟固定住，跑测试的时刻不影响结果
2. llm.price_at(now)：这一刻该用哪份价目表（空闲 PRICE / 高峰 PRICE_PEAK）
3. app.ask_stream：客人进门那一刻取价目表，建账本时递进去；done 里的账单按这个价算
4. calling.tool_spec：说明书里删掉模型用不上的 title，工具描述只递一遍
5. tools.CalcQuery：expression 的说明把字符表放行的符号都列出来（P022 欠的小数点）

先红后绿的步骤见 W4 讲义 5。
"""

import asyncio
import json
from datetime import datetime, timedelta, timezone

from p2_research_agent import app as api
from p2_research_agent import budget
from p2_research_agent import calling
from p2_research_agent import llm
from p2_research_agent.tools import CalcQuery, PopulationQuery, WeatherQuery

TOOLS = [WeatherQuery, CalcQuery, PopulationQuery]
BEIJING = timezone(timedelta(hours=8))
QUESTION = "北京和上海今天的气温相差多少度？"
FINAL = "北京和上海今天的气温相差 8 度。"
USAGE = {"prompt_tokens": 1000, "completion_tokens": 50, "prompt_cache_hit_tokens": 0}


def at(day: int, hour: int, minute: int = 0) -> float:
    """2026-11-30 是周一。day 写周几减一（0 = 周一），回北京时间那一刻的时间戳"""
    return (datetime(2026, 11, 30, tzinfo=BEIJING) + timedelta(days=day, hours=hour, minutes=minute)).timestamp()


def card(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


class Scripted:
    """假的打电话方式：按顺序回放，每条是 (模型说的话, tool_calls, 用量)"""
    def __init__(self, *replies):
        self.replies, self.count = replies, 0

    async def __call__(self, payload):
        content, calls, usage = self.replies[self.count]
        self.count += 1
        return {"choices": [{"finish_reason": "tool_calls" if calls else "stop",
                             "message": {"role": "assistant", "content": content, "tool_calls": calls}}],
                "usage": usage}


def bill(question=QUESTION, **options) -> dict:
    """跑完一条流，回 done 里的账单"""
    async def consume():
        return [chunk async for chunk in api.ask_stream(question, **options)]
    last = asyncio.run(consume())[-1]
    return json.loads(last[len("data: "):])["bill"]


# ---------- llm.is_peak：什么时候是高峰 ----------

def test_weekday_mornings_and_afternoons_are_peak():
    assert [llm.is_peak(at(0, 9)), llm.is_peak(at(0, 11, 59)), llm.is_peak(at(0, 14)), llm.is_peak(at(0, 17, 59))] == [True] * 4
    assert llm.is_peak(at(4, 10))                                  # 周五上午也是高峰


def test_lunch_night_and_the_minutes_before_are_off_peak():
    assert [llm.is_peak(at(0, 8, 59)), llm.is_peak(at(0, 12)), llm.is_peak(at(0, 13, 59)),
            llm.is_peak(at(0, 18)), llm.is_peak(at(0, 23, 30)), llm.is_peak(at(0, 0))] == [False] * 6


def test_weekends_are_off_peak_all_day():
    assert [llm.is_peak(at(5, 10)), llm.is_peak(at(5, 15)), llm.is_peak(at(6, 10)), llm.is_peak(at(6, 16))] == [False] * 4


def test_peak_is_decided_on_beijing_time_not_on_the_machine():
    one_am_utc = datetime(2026, 11, 30, 1, 0, tzinfo=timezone.utc).timestamp()      # 伦敦凌晨 1 点 = 北京 9 点整
    assert llm.is_peak(one_am_utc) is True


# ---------- llm.price_at + /ask：账本用哪份价目表 ----------

def test_price_at_picks_the_table_for_that_moment():
    assert llm.PRICE_PEAK == {name: 2 * price for name, price in llm.PRICE.items()}
    assert llm.price_at(at(0, 10)) is llm.PRICE_PEAK and llm.price_at(at(5, 10)) is llm.PRICE
    assert llm.price_at() is (llm.PRICE_PEAK if llm.is_peak() else llm.PRICE)     # 不传钟就看现在


def test_ask_prices_the_bill_at_the_time_the_guest_walks_in(monkeypatch):
    """客人进门那一刻取价目表：高峰时段进门的客人，账单按高峰价算"""
    monkeypatch.setattr(llm, "price_at", lambda now=None: llm.PRICE_PEAK, raising=False)
    fake = Scripted(("", [card("WeatherQuery", '{"city": "北京"}', "call_a")], USAGE), (FINAL, [], USAGE))
    assert bill(brain=fake) == {"calls": 2, "prompt_tokens": 2000, "completion_tokens": 100,
                                "spent": round(llm.cost(USAGE, llm.PRICE_PEAK) * 2, 6)}
    monkeypatch.setattr(llm, "price_at", lambda now=None: llm.PRICE)
    assert bill(brain=Scripted((FINAL, [], USAGE)))["spent"] == round(llm.cost(USAGE, llm.PRICE), 6)


def test_a_ledger_handed_in_keeps_its_own_price(monkeypatch):
    """测试递进来的账本照旧：不看钟、不换价目表"""
    monkeypatch.setattr(llm, "price_at", lambda now=None: llm.PRICE_PEAK, raising=False)
    ledger = budget.Budget(limit_yuan=10.0, price=llm.PRICE)
    bill(brain=Scripted((FINAL, [], USAGE)), budget=ledger)
    assert ledger.report()["spent"] == round(llm.cost(USAGE, llm.PRICE), 6)


# ---------- calling.tool_spec：说明书只递模型用得上的部分 ----------

def test_tool_spec_has_no_titles():
    for model in TOOLS:
        assert "title" not in json.dumps(calling.tool_spec(model))


def test_tool_description_is_sent_once():
    for model in TOOLS:
        spec = calling.tool_spec(model)["function"]
        assert spec["description"] == model.__doc__ and "description" not in spec["parameters"]


def test_tool_spec_keeps_what_the_model_needs_to_fill_the_form():
    spec = calling.tool_spec(WeatherQuery)["function"]["parameters"]
    assert spec["type"] == "object" and spec["required"] == ["city"] and spec["additionalProperties"] is False
    assert spec["properties"]["unit"]["enum"] == ["celsius", "fahrenheit"]
    assert "城市名" in spec["properties"]["city"]["description"]                  # 参数说明留着：模型靠它填对


# ---------- tools.CalcQuery：说明和字符表说同一件事 ----------

def test_calc_description_lists_every_symbol_the_charset_allows():
    text = CalcQuery.model_json_schema()["properties"]["expression"]["description"]
    assert "数字" in text and "小数点" in text and "空格" in text         # 字符表放行的三样，说明里都点了名
    for symbol in "+-*/()":
        assert symbol in text
