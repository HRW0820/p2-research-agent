"""裸调真模型的最小封装：读 key、发一段对话、算钱。真发网络请求的只有 post 一个函数"""
import os
import time
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from openai import AsyncOpenAI

MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"
PRICE = {"hit": 0.02, "miss": 1.0, "out": 4.0}     # 空闲时段单价，元 / 百万 token；高峰时段（工作日 9-12 点、14-18 点）翻倍
PRICE_PEAK = {name: 2 * price for name, price in PRICE.items()}     # 高峰时段单价：空闲的两倍
BEIJING = timezone(timedelta(hours=8))         # DeepSeek 按北京时间分峰谷：换一台机器、换一个时区，账要算得一样


def is_peak(now: float | None = None) -> bool:
    """这一刻是不是高峰：北京时间周一到周五 9–12 点、14–18 点。周末全天是空闲价；法定节假日没算（见 README）"""
    moment = datetime.fromtimestamp(time.time() if now is None else now, BEIJING)   # 不传钟就看现在
    clock = moment.hour * 60 + moment.minute                                      # 一天换成「第几分钟」：比时段只剩一种比法
    return moment.weekday() < 5 and (9 * 60 <= clock < 12 * 60 or 14 * 60 <= clock < 18 * 60)


def price_at(now: float | None = None) -> dict:
    """这一刻该用哪份价目表"""
    return PRICE_PEAK if is_peak(now) else PRICE

def load_api_key(env_file: str = ".env") -> str:
    """读 DEEPSEEK_API_KEY。env_file 默认是当前目录的 .env：所以命令都要在仓库根目录运行"""
    load_dotenv(env_file)                          # 把文件里的 DEEPSEEK_API_KEY=... 装进环境变量；环境变量里已有的不覆盖
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise RuntimeError(f"没有找到 DEEPSEEK_API_KEY：请在仓库根目录的 {env_file} 里写一行 DEEPSEEK_API_KEY=你的key")
    return key

async def post(payload: dict) -> dict:
    """唯一真的发网络请求的函数。测试从来不碰它，只有验收脚本走这里"""
    thinking = payload.pop("thinking")             # SDK 不认 thinking 这个参数，只认 extra_body 里的
    client = AsyncOpenAI(base_url=BASE_URL, api_key=load_api_key())
    resp = await client.chat.completions.create(**payload, extra_body={"thinking": thinking})
    return resp.model_dump()                       # 整份响应变成字典：choices、usage 都在里面


async def chat(messages: list[dict], *, send=post, max_tokens: int = 256, temperature: float = 0.0,
               response_format: dict | None = None, tools: list | None = None):
    """发一段对话，返回 (回复文本, 用量, finish_reason, tool_calls)。send 可以换成假的：测试不花钱"""
    payload = {"model": MODEL, "messages": messages, "max_tokens": max_tokens,
    "temperature": temperature, "thinking": {"type": "disabled"}}     # 关思考：只要回答，不要思考过程
    if response_format:
        payload["response_format"] = response_format      # 要 JSON 模式才带上；不带时请求体还是 W3-S1 的五样
    if tools:
        payload["tools"] = tools                          # 工具说明书：不带时请求体和以前一模一样
    data = await send(payload)
    message = data["choices"][0]["message"]               # 回执里的那条回复：内容、为什么停、要调谁，都在它上面
    finish_reason = data["choices"][0]["finish_reason"]
    return message["content"], data["usage"], finish_reason, message.get("tool_calls") or []   # 没调工具时是空列表

def cost(usage: dict, price: dict = PRICE) -> float:
    """这次调用花了多少元。usage 就是响应里的用量"""
    hit = usage["prompt_cache_hit_tokens"]        # 缓存命中的输入：同样的开头，第二次起便宜很多
    miss = usage["prompt_tokens"] - hit           # 其余的输入
    return (hit * price["hit"] + miss * price["miss"] + usage["completion_tokens"] * price["out"]) / 1_000_000
