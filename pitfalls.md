# 踩坑日志（P2 新开，编号接 M1 的 P026；格式：现象 → 根因 → 修复 → 教训）

## P027 · 2026-12-01 · 两张图的 `messages` 都叫 `messages`，却一个拼一个盖：`ValueError: Channel 'messages' already exists with a different type`

- **现象**：W5-S1 备课，给观察点 1（无 reducer 的死循环演示）写坑图：新定义 `NoReducer(TypedDict)`，`messages: list` 不带 `Annotated` reducer，节点和条件边复用 `graph.py` 的 `ask_model` / `more_to_do`。`g2.add_node("ask_model", g.ask_model)` 一行就炸：`ValueError: Channel 'messages' already exists with a different type`——同一脚本里根本没建过第二张图。先后怀疑「全局单例先建了图」「pytest 同进程残留」，都不对；节点包一层无注解壳后 `add_node` 过了，`add_conditional_edges` 又炸同一行——条件边函数的注解也在注册。两层都包了壳才跑通，之后还有一环：`NoReducer` 被删了 `question: str` 字段（压行数），节点的 `state["question"]` 直接 `KeyError: 'question'`
- **根因**：LangGraph 的 `add_node` / `add_conditional_edges` 会拿**函数签名的类型注解**（`state: AgentState`）去注册 channel——注解里的 `Annotated[list, merge]` 声明 `messages` 是「带 reducer 的聚合通道」；而 `StateGraph(NoReducer)` 先注册了 `messages` 为普通 LastValue。同一个 StateGraph 的注册中心里，同名 channel 只允许一种类型。channel 不是「一个变量」，是「带更新规则的通道」；函数签名注解也是 schema 的一部分，不只是给 IDE 看的。TypedDict 没声明的键，进图的入参会被整个丢掉
- **修复**：坑图的节点和条件边各包一层无注解的壳函数（`async def node(state): return await g.ask_model(state)`、`def route(state): return g.more_to_do(state)`）；`NoReducer` 加回 `question: str`。主图的 `AgentState` 和 `graph.py` 一行没动
- **教训**：①**函数签名注解是会执行的 schema**：langgraph 的 `add_node` 把 `state: AgentState` 当 channel 声明注册——「注解只是文档」的直觉在框架里不成立 ②同一个 StateGraph 里，同名 channel 只能有一种更新规则；想演示另一种规则，要么换名、要么剥注解、要么单独进程 ③TypedDict 里没声明的键，进图就丢——压行数删字段，删的是功能不是排版 ④排「明明没建过第二张图却报 already exists」这种错，先查**注册时机**（谁在什么时刻向注册中心塞了什么），再怀疑全局状态——按报错字面顺序排查白绕两轮
