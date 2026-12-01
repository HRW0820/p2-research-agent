"""FC 版 ReAct 循环：没有 Thought / Action / Final Answer，也没有正则。模型递卡就是要用工具，不递卡就是在回答"""
from p2_research_agent import llm
from p2_research_agent.budget import OverBudget
from p2_research_agent.calling import ParseError, read_call, run_io, tool_spec
from p2_research_agent.errors import ToolError, error_message
import asyncio

MAX_STEPS = 8                           # 保险丝：最多问模型几轮


async def execute(call: dict, models: list, latency: float = 0.0):
    """模型递回来的一张卡：填表、执行，回 (工具名, 结果文字)。卡填错、工具出错都不往外抛，包成错误消息当结果"""
    name = call["function"]["name"]
    try:
        form = read_call(call, models)
        return form.__class__.__name__, await run_io(form, latency)
    except ParseError as e:             # 卡填错了：错在哪 + 怎么改，递回去让模型下一轮自己改
        return name, error_message("bad_arguments", str(e), "照参数说明重新填一次；客人话里没有的信息不要填")
    except ToolError as e:              # 工具自己说干不了：用它给的类别和改法
        return name, error_message(e.kind, e.message, e.hint)
    except Exception as e:              # 没想到的异常也不能让循环断掉
        return name, error_message("tool_crashed", f"{type(e).__name__}: {e}", "换一个参数再试一次；还不行就告诉客人这个工具现在用不了")

async def react_events(question: str, models: list, *, send=llm.post, max_steps: int = MAX_STEPS, temperature: float = 0.0,
                       budget=None, latency: float = 0.0):
    """每发生一件事就 yield 一条。一轮 = 问模型一次 + 把它递的几张卡同时执行、挨个递回去。budget 给了就记账，钱超了不再打电话；latency 是每张卡执行前假装等几秒"""
    messages = [{"role": "user", "content": question}]
    tools = [tool_spec(m) for m in models]
    for step in range(1, max_steps + 1):
        content, usage, _, calls = await llm.chat(messages, tools=tools, send=send, temperature=temperature)
        reason = ""                    # 非空 = 钱超了
        if budget:
            try:
                budget.charge(usage)   # 每打完一次电话记一笔，最后一次也记：账要记全
            except OverBudget as e:
                reason = str(e)
        yield {"type": "step", "step": step, "text": content}
        if not calls:                  # 没递卡：这段话就是最终回答（钱超了也照常交付：活已经干完了）
            yield {"type": "final", "step": step, "text": content}
            return
        if reason:                     # 钱超了，模型还要用工具：不再打电话，用账单代替答案
            yield {"type": "final", "step": step, "text": f"[预算用完] {reason} —— 这一轮之后不再打电话"}
            return
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        results = await asyncio.gather(*(execute(call, models, latency) for call in calls))   # W1 的 gather：几张卡同时开工，全部干完才往下走
        for call, (name, observation) in zip(calls, results):      # 结果按卡的顺序排：谁先干完不影响，递回去时对得上号
            yield {"type": "observation", "step": step, "tool": name, "text": observation}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": observation})
    yield {"type": "final", "step": max_steps, "text": f"[强制终止] 超过 {max_steps} 步还没回答 —— 防死循环的保险丝"}

async def run_react(question: str, models: list, **options) -> str:
    """整箱拿：只要最后那句回答"""
    last = ""
    async for event in react_events(question, models, **options):
        last = event["text"]
    return last