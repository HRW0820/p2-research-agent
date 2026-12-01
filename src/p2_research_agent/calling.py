"""Function Calling：把几张表格写成说明书递给模型，让它自己挑一张填"""
import json
import asyncio
from pydantic import ValidationError

from p2_research_agent import llm
from p2_research_agent.structured import ParseError
from p2_research_agent.tools import CalcQuery, WeatherQuery, format_validation_error, calculate

def tool_spec(model) -> dict:
    """一张表格变成 API 认的说明书：叫什么、收哪些参数（JSON Schema 由 Pydantic 现生成，再删掉模型用不上的部分）"""
    schema = model.model_json_schema()
    schema.pop("title", None)                 # "WeatherQuery" 这种标题模型用不上：名字已经在 name 里
    schema.pop("description", None)           # 工具描述只在 function.description 里递一遍，不递两遍
    for field in schema.get("properties", {}).values():
        field.pop("title", None)              # 每个参数的标题（"City"、"Unit"）也用不上：参数名就是键
    return {"type": "function", "function": {"name": model.__name__, "description": model.__doc__ or "",
                                             "parameters": schema}}


def read_call(call: dict, models: list):
    """模型递回来的一次调用：找到对应的表格，把参数填进去过安检"""
    name = call["function"]["name"]                       # 两层：先 function 再 name
    model = {m.__name__: m for m in models}.get(name)     # 表格名 → 表格；找不到就是 None
    if model is None:
        raise ParseError(f"模型调了一个不存在的工具：{name}")
    try:
        data = json.loads(call["function"]["arguments"])  # arguments 是一段 JSON 文本，不是字典
        return model.model_validate(data)                 # W1 的安检机：W3-S2 的第二道关，原样搬过来
    except ValidationError as e:
        raise ParseError(f"工具 {name} 的参数不对：{format_validation_error(e)}") from e
    except json.JSONDecodeError as e:
        raise ParseError(f"工具 {name} 的参数不是合法的 JSON：{e.msg}") from e


async def decide(question: str, models: list, **options) -> list:
    """让模型自己挑表格，返回填好的表格列表（按模型递出来的顺序）。一张都没挑时是空列表"""
    tools = [tool_spec(m) for m in models]
    _, _, _, calls = await llm.chat([{"role": "user", "content": question}], tools=tools, **options)
    return [read_call(call, models) for call in calls]


def run(query) -> str:
    """执行一张填好的表格，返回一段文字。计算器是真的；天气和人口查假账本，查不到就说查不到"""
    if isinstance(query, CalcQuery):
        return calculate(query.expression)
    if isinstance(query, WeatherQuery):
        temp = {"北京": 12, "上海": 20, "广州": 25}.get(query.city)         # 假天气账本，和 W2 的 get_weather 同一本
        if temp is None:
            return f"未知城市：{query.city}"
        if query.unit == "fahrenheit":                      # 卡上选了华氏才换算
            return f"{query.city}今天晴，{temp * 9 / 5 + 32}°F"
        return f"{query.city}今天晴，{temp}°C"
    people = {"北京": 2189, "上海": 2487, "广州": 1882}.get(query.city)    # 假人口账本，单位：万人
    return f"{query.city}常住人口约 {people} 万" if people is not None else f"未知城市：{query.city}"


async def ask(question: str, models: list, **options) -> str:
    """完整一轮：模型挑表 → 执行 → 结果递回去 → 模型总结。回的是模型最后说的那段话"""
    messages = [{"role": "user", "content": question}]
    tools = [tool_spec(m) for m in models]
    content, _, _, calls = await llm.chat(messages, tools=tools, **options)
    if not calls:                                   # 模型觉得不用调工具，直接说话了（比如问"你好"）
        return content
    messages.append({"role": "assistant", "content": content, "tool_calls": calls})   # 原样抄回它刚才的话
    for call, form in zip(calls, [read_call(c, models) for c in calls]):
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": run(form)})
    text, _, _, _ = await llm.chat(messages, **options)   # 第二次不带 tools：这次只要它总结
    return text

async def run_io(query, latency: float = 0.0) -> str:
    """给 Agent 循环用：账本还是 run 那一本，只是先等 latency 秒，装成一次网络请求"""
    await asyncio.sleep(latency)             # 等的时候让出控制权：同一轮里别的卡趁这段时间开工
    return run(query)