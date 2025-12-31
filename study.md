# Yuxi-Know 项目学习指南 - 后端与 Agent 开发深度解析

> 本文档专为前端开发工程师编写，帮助你系统地理解 Yuxi-Know 项目中的后端架构和 Agent 开发模式。

---

## 目录

1. [项目概览](#1-项目概览)
2. [技术栈分析](#2-技术栈分析)
3. [后端架构详解](#3-后端架构详解)
4. [Agent 系统核心概念](#4-agent-系统核心概念)
5. [LangGraph 工作流详解](#5-langgraph-工作流详解)
6. [中间件系统](#6-中间件系统)
7. [工具系统详解](#7-工具系统详解)
8. [MCP 协议集成](#8-mcp-协议集成)
9. [对话存储系统](#9-对话存储系统)
10. [实战示例：创建自定义 Agent](#10-实战示例创建自定义-agent)
11. [关键概念总结](#11-关键概念总结)

---

## 1. 项目概览

Yuxi-Know 是一个基于大模型的智能知识库与知识图谱智能体开发平台，核心特点：

- **RAG 技术**：检索增强生成，结合知识库进行智能问答
- **知识图谱**：支持知识图谱的查询和可视化
- **多智能体协作**：支持主智能体与子智能体的协作
- **LangGraph v1**：基于最新的 LangGraph 框架构建工作流

### 1.1 项目目录结构

```
Yuxi-Know/
├── server/              # FastAPI 后端服务
│   ├── main.py          # 应用入口和中间件配置
│   ├── routers/         # API 路由
│   │   ├── chat_router.py      # 聊天相关 API (核心)
│   │   ├── auth_router.py      # 认证 API
│   │   └── knowledge_router.py # 知识库 API
│   ├── services/        # 业务服务层
│   └── utils/           # 工具类
├── src/                 # 核心业务逻辑
│   ├── agents/          # 智能体系统 (重点学习)
│   │   ├── __init__.py  # AgentManager 智能体管理器
│   │   ├── common/      # 通用基类和工具
│   │   ├── chatbot/     # Chatbot 智能体实现
│   │   ├── deep_agent/  # 深度分析智能体
│   │   └── reporter/    # 报告生成智能体
│   ├── storage/         # 数据存储层
│   ├── knowledge/       # 知识库相关
│   └── utils/           # 通用工具
└── web/                 # Vue.js 前端 (你熟悉的部分)
```

---

## 2. 技术栈分析

### 2.1 核心依赖

```toml
# 主要技术栈 (来自 pyproject.toml)
langchain>=1.2.0              # LLM 编排框架
langgraph>=1.0.1              # 工作流/状态机框架
fastapi>=0.121                # 异步 Web 框架
sqlalchemy[asyncio]>=2.0.0    # 异步 ORM
langchain-mcp-adapters>=0.1.9 # MCP 协议适配器
```

### 2.2 技术栈关系图

```mermaid
graph TB
    subgraph "前端层"
        Vue[Vue.js 前端]
    end
    
    subgraph "API 层"
        FastAPI[FastAPI 路由]
        Middleware[中间件链]
    end
    
    subgraph "Agent 层"
        AM[AgentManager<br>智能体管理器]
        BA[BaseAgent<br>基类]
        CA[ChatbotAgent]
        DA[DeepAgent]
    end
    
    subgraph "LangGraph 工作流"
        Graph[CompiledStateGraph]
        State[BaseState<br>状态]
        Context[BaseContext<br>上下文配置]
        MW[Middleware<br>中间件]
    end
    
    subgraph "工具层"
        Tools[内置工具]
        MCP[MCP 服务器]
        KB[知识库检索]
    end
    
    subgraph "存储层"
        DB[(PostgreSQL)]
        SQLite[(SQLite<br>Checkpointer)]
    end
    
    Vue -->|HTTP/SSE| FastAPI
    FastAPI --> Middleware
    Middleware --> AM
    AM --> BA
    BA --> CA
    BA --> DA
    CA --> Graph
    DA --> Graph
    Graph --> State
    Graph --> Context
    Graph --> MW
    MW --> Tools
    Tools --> MCP
    Tools --> KB
    Graph --> SQLite
    FastAPI --> DB
```

---

## 3. 后端架构详解

### 3.1 FastAPI 应用入口

**文件**: `server/main.py`

```python
from fastapi import FastAPI
from server.routers import router

app = FastAPI(lifespan=lifespan)
app.include_router(router, prefix="/api")

# 中间件链 (从下往上执行)
app.add_middleware(AccessLogMiddleware)      # 访问日志
app.add_middleware(LoginRateLimitMiddleware) # 登录限流
app.add_middleware(AuthMiddleware)           # 认证
```

> **前端视角**：这就像 Vue Router 的守卫一样，每个请求都要经过这些中间件的检查。

### 3.2 核心 API 路由：chat_router.py

这是与 Agent 交互的核心接口。

**文件**: `server/routers/chat_router.py`

#### 3.2.1 获取智能体列表

```python
@chat.get("/agent")
async def get_agent(current_user: User = Depends(get_required_user)):
    """获取所有可用智能体的基本信息"""
    agents_info = await agent_manager.get_agents_info()
    return {"agents": agents}
```

#### 3.2.2 与智能体对话 (SSE 流式响应)

```python
@chat.post("/agent/{agent_id}")
async def chat_agent(
    agent_id: str,
    query: str = Body(...),
    config: dict = Body({}),
    ...
):
    """使用特定智能体进行对话"""
    
    async def stream_messages():
        # 1. 构建消息
        human_message = HumanMessage(content=query)
        
        # 2. 获取智能体实例
        agent = agent_manager.get_agent(agent_id)
        
        # 3. 流式调用智能体
        async for msg, metadata in agent.stream_messages(messages, input_context=input_context):
            if isinstance(msg, AIMessageChunk):
                # 流式返回 AI 响应
                yield make_chunk(content=msg.content, status="loading")
            else:
                # 返回工具调用等其他消息
                yield make_chunk(msg=msg_dict, status="loading")
        
        # 4. 完成标记
        yield make_chunk(status="finished")
    
    return StreamingResponse(stream_messages(), media_type="application/json")
```

> **关键理解**：
> - 使用 `StreamingResponse` 实现 SSE (Server-Sent Events)
> - 前端可以实时接收 AI 的生成内容
> - `agent.stream_messages()` 是核心调用方法

---

## 4. Agent 系统核心概念

### 4.1 AgentManager - 智能体管理器

**文件**: `src/agents/__init__.py`

AgentManager 是整个 Agent 系统的入口，使用单例模式管理所有智能体。

```python
class AgentManager(metaclass=SingletonMeta):
    def __init__(self):
        self._classes = {}      # 存储智能体类
        self._instances = {}    # 存储智能体实例
    
    def auto_discover_agents(self):
        """自动发现并注册 src/agents/ 下的所有智能体"""
        agents_dir = Path(__file__).parent
        for item in agents_dir.iterdir():
            if not item.is_dir() or item.name.startswith("_"):
                continue
            # 动态导入并注册
            module = importlib.import_module(f"src.agents.{item.name}")
            for name, obj in inspect.getmembers(module):
                if issubclass(obj, BaseAgent) and obj is not BaseAgent:
                    self.register_agent(obj)
    
    def get_agent(self, agent_id, reload=False):
        """获取智能体实例 (懒加载)"""
        if agent_id not in self._instances:
            agent_class = self._classes[agent_id]
            self._instances[agent_id] = agent_class()
        return self._instances[agent_id]

# 应用启动时自动发现和初始化
agent_manager = AgentManager()
agent_manager.auto_discover_agents()
agent_manager.init_all_agents()
```

> **核心机制**：
> 1. **自动发现**：遍历 `src/agents/` 下的所有子目录
> 2. **懒加载**：第一次请求时才实例化智能体
> 3. **单例管理**：每个智能体类只有一个实例

### 4.2 BaseAgent - 智能体基类

**文件**: `src/agents/common/base.py`

这是所有智能体的父类，定义了智能体的基本结构和行为。

```python
class BaseAgent:
    """所有智能体的基类"""
    
    name = "base_agent"              # 智能体名称
    description = "base_agent"       # 智能体描述
    capabilities: list[str] = []     # 能力列表，如 ["file_upload", "web_search"]
    context_schema: type[BaseContext] = BaseContext  # 配置 schema
    
    def __init__(self):
        self.graph = None            # LangGraph 工作流
        self.checkpointer = None     # 状态持久化器
        self.workdir = Path(...)     # 工作目录
    
    @abstractmethod
    async def get_graph(self) -> CompiledStateGraph:
        """获取编译后的 LangGraph 工作流 (子类必须实现)"""
        pass
    
    async def stream_messages(self, messages, input_context=None):
        """流式调用智能体"""
        graph = await self.get_graph()
        context = self.context_schema.from_file(...)
        
        async for msg, metadata in graph.astream(
            {"messages": messages},
            stream_mode="messages",
            context=context,
        ):
            yield msg, metadata
    
    async def get_info(self):
        """获取智能体信息 (用于 API 返回)"""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "configurable_items": self.context_schema.get_configurable_items(),
            ...
        }
```

### 4.3 BaseContext - 上下文配置

**文件**: `src/agents/common/context.py`

配置系统使用 Python dataclass，支持 UI 动态配置。

```python
@dataclass(kw_only=True)
class BaseContext:
    """智能体配置基类"""
    
    thread_id: str = field(
        default_factory=lambda: str(uuid.uuid4()),
        metadata={"name": "线程ID", "configurable": False}
    )
    
    system_prompt: str = field(
        default="You are a helpful assistant.",
        metadata={"name": "系统提示词", "description": "智能体的角色定义"}
    )
    
    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="default_model",
        metadata={"name": "智能体模型", "options": []}
    )
    
    @classmethod
    def get_configurable_items(cls):
        """获取可配置项 (供前端 UI 使用)"""
        configurable_items = {}
        for f in fields(cls):
            if f.metadata.get("configurable", True):
                configurable_items[f.name] = {
                    "type": cls._get_type_name(f.type),
                    "name": f.metadata.get("name"),
                    "options": f.metadata.get("options", []),
                    "default": f.default,
                    ...
                }
        return configurable_items
    
    @classmethod
    def from_file(cls, module_name, input_context=None):
        """从 YAML 文件加载配置"""
        context = cls()
        # 加载文件配置
        if os.path.exists(config_file_path):
            with open(config_file_path) as f:
                file_config = yaml.safe_load(f)
            context.update(file_config)
        # 运行时配置覆盖
        if input_context:
            context.update(input_context)
        return context
```

> **配置优先级**：
> 1. 运行时配置 (API 请求参数) - 最高
> 2. 文件配置 (config.yaml) - 中等
> 3. 类默认值 - 最低

### 4.4 BaseState - 工作流状态

**文件**: `src/agents/common/state.py`

```python
@dataclass
class BaseState:
    """LangGraph 工作流的状态定义"""
    
    # 消息列表，使用 add_messages 函数合并新消息
    messages: Annotated[Sequence[AnyMessage], add_messages] = field(default_factory=list)
```

> **理解 `Annotated[..., add_messages]`**：
> - 这是 LangGraph 的状态更新方式
> - `add_messages` 表示新消息会追加到列表中，而不是替换
> - 类似于 Redux 的 reducer 概念

---

## 5. LangGraph 工作流详解

### 5.1 什么是 LangGraph？

LangGraph 是 LangChain 团队开发的工作流框架，用于构建复杂的 AI 应用。

```mermaid
graph LR
    A[用户输入] --> B{LLM 节点}
    B -->|需要工具| C[工具节点]
    C --> B
    B -->|完成| D[输出]
```

### 5.2 ChatbotAgent 实现分析

**文件**: `src/agents/chatbot/graph.py`

```python
class ChatbotAgent(BaseAgent):
    name = "智能体助手"
    description = "基础的对话机器人，可以回答问题，默认不使用任何工具。"
    capabilities = ["file_upload"]  # 声明支持的能力
    
    def __init__(self):
        super().__init__()
        self.context_schema = Context  # 使用自定义配置类
    
    def get_tools(self):
        """返回可用工具列表"""
        base_tools = get_tools()
        base_tools.append(calc_agent_tool)  # 添加子智能体工具
        return base_tools
    
    async def get_graph(self):
        """构建 LangGraph 工作流"""
        if self.graph:
            return self.graph
        
        # 创建动态工具中间件
        dynamic_tool_middleware = DynamicToolMiddleware(
            base_tools=self.get_tools(),
            mcp_servers=list(MCP_SERVERS.keys())
        )
        await dynamic_tool_middleware.initialize_mcp_tools()
        
        # 使用 create_agent 创建智能体工作流
        graph = create_agent(
            model=load_chat_model("default_model"),
            tools=get_tools(),
            middleware=[
                context_aware_prompt,      # 动态系统提示词
                inject_attachment_context, # 附件上下文注入
                context_based_model,       # 动态模型选择
                dynamic_tool_middleware,   # 动态工具选择
                ModelRetryMiddleware(),    # 模型重试
            ],
            checkpointer=await self._get_checkpointer(),
        )
        
        self.graph = graph
        return graph
```

### 5.3 DeepAgent 实现分析 (高级)

**文件**: `src/agents/deep_agent/graph.py`

DeepAgent 展示了更复杂的多智能体协作模式：

```python
# 定义子智能体配置
research_sub_agent = {
    "name": "research-agent",
    "description": "利用搜索工具，用于研究更深入的问题。",
    "system_prompt": "你是一位专注的研究员...",
    "tools": search_tools,
}

critique_sub_agent = {
    "name": "critique-agent",
    "description": "用于评论最终报告。",
    "system_prompt": "你是一位专注的编辑...",
}

class DeepAgent(BaseAgent):
    capabilities = ["file_upload", "todo", "files", "reload_graph"]
    
    async def get_graph(self):
        graph = create_agent(
            model=model,
            tools=tools,
            middleware=[
                context_based_model,
                context_aware_prompt,
                inject_attachment_context,
                TodoListMiddleware(),        # 待办事项管理
                FilesystemMiddleware(),      # 文件系统操作
                SubAgentMiddleware(          # 子智能体协作
                    subagents=[critique_sub_agent, research_sub_agent],
                    general_purpose_agent=True,
                ),
                SummarizationMiddleware(...), # 上下文压缩
                PatchToolCallsMiddleware(),   # 工具调用修复
            ],
            checkpointer=await self._get_checkpointer(),
        )
        return graph
```

> **DeepAgent 工作流程**：
> 1. 用户提问 → 主智能体分析
> 2. 调用 research-agent 进行深度研究
> 3. 将研究结果写入 `final_report.md`
> 4. 调用 critique-agent 评审报告
> 5. 根据反馈修改报告
> 6. 循环直到满意

---

## 6. 中间件系统

### 6.1 中间件概念

中间件是 LangGraph 的核心机制，用于在 LLM 调用前后进行处理。

```mermaid
graph LR
    Request[请求] --> MW1[中间件1]
    MW1 --> MW2[中间件2]
    MW2 --> LLM[LLM 调用]
    LLM --> MW2
    MW2 --> MW1
    MW1 --> Response[响应]
```

### 6.2 动态提示词中间件

**文件**: `src/agents/common/middlewares/context_middlewares.py`

```python
from langchain.agents.middleware import dynamic_prompt, wrap_model_call

@dynamic_prompt
def context_aware_prompt(request: ModelRequest) -> str:
    """从运行时上下文动态生成系统提示词"""
    return request.runtime.context.system_prompt
```

> **工作原理**：
> - `@dynamic_prompt` 装饰器将函数标记为提示词中间件
> - 函数从 `request.runtime.context` 获取配置
> - 返回的字符串会被设置为系统提示词

### 6.3 动态模型选择中间件

```python
@wrap_model_call
async def context_based_model(request: ModelRequest, handler) -> ModelResponse:
    """从运行时上下文动态选择模型"""
    model_spec = request.runtime.context.model
    model = load_chat_model(model_spec)
    
    # 覆盖请求中的模型
    request = request.override(model=model)
    return await handler(request)
```

### 6.4 动态工具中间件

**文件**: `src/agents/common/middlewares/dynamic_tool_middleware.py`

```python
class DynamicToolMiddleware(AgentMiddleware):
    """动态工具选择中间件 - 支持 MCP 工具的动态加载"""
    
    def __init__(self, base_tools, mcp_servers=None):
        self.tools = base_tools
        self._all_mcp_tools = {}
        self._mcp_servers = mcp_servers or []
    
    async def initialize_mcp_tools(self):
        """预加载所有 MCP 工具"""
        for mcp_name in self._mcp_servers:
            mcp_tools = await get_mcp_tools(mcp_name)
            self._all_mcp_tools[mcp_name] = mcp_tools
            self.tools.extend(mcp_tools)
    
    async def awrap_model_call(self, request, handler):
        """根据配置筛选启用的工具"""
        selected_tools = request.runtime.context.tools
        selected_mcps = request.runtime.context.mcps
        
        enabled_tools = []
        
        # 筛选基础工具
        if selected_tools:
            enabled_tools = [t for t in self.tools if t.name in selected_tools]
        
        # 筛选 MCP 工具
        if selected_mcps:
            for mcp in selected_mcps:
                if mcp in self._all_mcp_tools:
                    enabled_tools.extend(self._all_mcp_tools[mcp])
        
        request = request.override(tools=enabled_tools)
        return await handler(request)
```

---

## 7. 工具系统详解

### 7.1 工具定义方式

**文件**: `src/agents/common/tools.py`

#### 方式一：使用 @tool 装饰器

```python
from langchain.tools import tool

@tool(name_or_callable="计算器", description="进行数学运算")
def calculator(a: float, b: float, operation: str) -> float:
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    # ...
```

#### 方式二：使用 StructuredTool

```python
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

class KnowledgeRetrieverModel(BaseModel):
    query_text: str = Field(description="查询关键词")
    operation: str = Field(default="search", description="操作类型")

# 动态创建工具
kb_tool = StructuredTool.from_function(
    coroutine=retriever_wrapper,  # 异步函数
    name="知识库工具",
    description="检索知识库内容",
    args_schema=KnowledgeRetrieverModel,
)
```

### 7.2 工具类型

```python
def get_buildin_tools():
    """获取所有内置工具"""
    tools = []
    
    # 1. 知识库工具 (动态生成)
    tools.extend(get_kb_based_tools())
    
    # 2. 静态工具
    tools.extend(get_static_tools())  # 计算器、知识图谱查询、人工审批
    
    # 3. MySQL 工具
    tools.extend(get_mysql_tools())
    
    return tools

def get_static_tools():
    """静态工具"""
    static_tools = [
        query_knowledge_graph,    # 知识图谱查询
        get_approved_user_goal,   # 人工审批
        calculator,               # 计算器
    ]
    
    # 可选：网页搜索
    if config.enable_web_search:
        static_tools.append(TavilySearch(...))
    
    return static_tools
```

### 7.3 人工审批工具 (Human-in-the-Loop)

```python
from langgraph.types import interrupt

@tool(name_or_callable="人工审批工具", description="在执行重要操作前获得人类确认")
def get_approved_user_goal(operation_description: str) -> dict:
    """请求人工审批"""
    
    interrupt_info = {
        "question": "是否批准以下操作？",
        "operation": operation_description,
    }
    
    # 触发中断，等待人工审批
    is_approved = interrupt(interrupt_info)
    
    if is_approved:
        return {"approved": True, "message": f"✅ 操作已批准"}
    else:
        return {"approved": False, "message": f"❌ 操作被拒绝"}
```

> **前端配合**：
> 1. 后端返回 `status: "human_approval_required"` 
> 2. 前端显示审批 UI
> 3. 用户点击批准/拒绝
> 4. 调用 `POST /api/chat/agent/{agent_id}/resume` 继续流程

---

## 8. MCP 协议集成

### 8.1 什么是 MCP？

MCP (Model Context Protocol) 是一个标准化协议，用于连接 AI 模型和外部工具/服务。

### 8.2 MCP 配置

**文件**: `src/agents/common/mcp.py`

```python
# MCP 服务器配置
MCP_SERVERS = {
    "sequentialthinking": {
        "url": "https://remote.mcpservers.org/sequentialthinking/mcp",
        "transport": "streamable_http",
    },
    # 本地 MCP 服务器示例
    # "time": {
    #     "command": "uvx",
    #     "args": ["mcp-server-time"],
    #     "transport": "stdio",
    # },
}

async def get_mcp_tools(server_name: str) -> list:
    """获取 MCP 服务器的工具"""
    global _mcp_tools_cache
    
    if server_name in _mcp_tools_cache:
        return _mcp_tools_cache[server_name]
    
    client = await get_mcp_client({server_name: MCP_SERVERS[server_name]})
    tools = await client.get_tools()
    
    _mcp_tools_cache[server_name] = tools
    return tools
```

### 8.3 MCP 工具使用流程

```mermaid
sequenceDiagram
    participant Agent as 智能体
    participant MW as DynamicToolMiddleware
    participant MCP as MCP 服务器
    
    Agent->>MW: 初始化 (get_graph)
    MW->>MCP: 连接并获取工具列表
    MCP-->>MW: 返回工具定义
    MW->>Agent: 工具注册完成
    
    Note over Agent,MCP: 运行时
    Agent->>MW: 请求调用工具
    MW->>MCP: 执行工具
    MCP-->>MW: 返回结果
    MW-->>Agent: 工具结果
```

---

## 9. 对话存储系统

### 9.1 数据模型

**文件**: `src/storage/conversation/manager.py`

```python
class ConversationManager:
    """对话存储管理器"""
    
    async def create_conversation(
        self,
        user_id: str,
        agent_id: str,
        title: str = None,
        thread_id: str = None,
    ) -> Conversation:
        """创建新对话"""
        conversation = Conversation(
            thread_id=thread_id or str(uuid.uuid4()),
            user_id=user_id,
            agent_id=agent_id,
            title=title or "New Conversation",
            status="active",
        )
        self.db.add(conversation)
        await self.db.commit()
        return conversation
    
    async def add_message(
        self,
        conversation_id: int,
        role: str,           # user/assistant/system/tool
        content: str,
        message_type: str,   # text/tool_call/tool_result/multimodal_image
        image_content: str = None,
    ) -> Message:
        """添加消息"""
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            message_type=message_type,
            image_content=image_content,
        )
        self.db.add(message)
        await self.db.commit()
        return message
    
    async def add_tool_call(
        self,
        message_id: int,
        tool_name: str,
        tool_input: dict,
        tool_output: str = None,
        status: str = "pending",
    ) -> ToolCall:
        """添加工具调用记录"""
        # ...
```

### 9.2 数据结构

```mermaid
erDiagram
    Conversation {
        int id PK
        string thread_id UK
        string user_id
        string agent_id
        string title
        string status
        json extra_metadata
        datetime created_at
        datetime updated_at
    }
    
    Message {
        int id PK
        int conversation_id FK
        string role
        text content
        string message_type
        text image_content
        json extra_metadata
        datetime created_at
    }
    
    ToolCall {
        int id PK
        int message_id FK
        string tool_name
        json tool_input
        text tool_output
        string status
        string langgraph_tool_call_id
    }
    
    Conversation ||--o{ Message : contains
    Message ||--o{ ToolCall : has
```

---

## 10. 实战示例：创建自定义 Agent

### 10.1 目录结构

```
src/agents/my_agent/
├── __init__.py      # 导出智能体类
├── graph.py         # 智能体定义
├── context.py       # 配置定义
├── tools.py         # 自定义工具
└── metadata.toml    # 元数据（名称、描述、示例）
```

### 10.2 实现步骤

#### Step 1: 定义配置 (context.py)

```python
from dataclasses import dataclass, field
from src.agents.common import BaseContext

@dataclass(kw_only=True)
class MyContext(BaseContext):
    """自定义智能体配置"""
    
    system_prompt: str = field(
        default="你是一个专业的代码助手，擅长解答编程问题。",
        metadata={"name": "系统提示词", "description": "定义智能体角色"}
    )
    
    # 自定义配置项
    code_language: str = field(
        default="python",
        metadata={
            "name": "编程语言",
            "options": ["python", "javascript", "go", "rust"],
            "description": "偏好的编程语言"
        }
    )
```

#### Step 2: 定义工具 (tools.py)

```python
from langchain.tools import tool

@tool(name_or_callable="代码格式化", description="格式化代码")
def format_code(code: str, language: str = "python") -> str:
    """格式化代码"""
    # 实现代码格式化逻辑
    return formatted_code

def get_tools():
    return [format_code]
```

#### Step 3: 实现智能体 (graph.py)

```python
from langchain.agents import create_agent
from src.agents.common import BaseAgent, load_chat_model
from src.agents.common.middlewares import context_aware_prompt, context_based_model

from .context import MyContext
from .tools import get_tools

class MyAgent(BaseAgent):
    name = "代码助手"
    description = "专业的代码助手，擅长解答编程问题"
    capabilities = ["file_upload"]
    
    def __init__(self):
        super().__init__()
        self.context_schema = MyContext
    
    async def get_graph(self):
        if self.graph:
            return self.graph
        
        graph = create_agent(
            model=load_chat_model("default_model"),
            tools=get_tools(),
            middleware=[
                context_aware_prompt,
                context_based_model,
            ],
            checkpointer=await self._get_checkpointer(),
        )
        
        self.graph = graph
        return graph
```

#### Step 4: 导出 (__init__.py)

```python
from .graph import MyAgent

__all__ = ["MyAgent"]
```

#### Step 5: 元数据 (metadata.toml)

```toml
name = "代码助手"
description = "专业的代码助手，擅长解答编程问题、代码审查、bug修复等"

[[examples]]
title = "代码解释"
prompt = "请解释这段 Python 代码的作用"

[[examples]]
title = "代码优化"
prompt = "如何优化这个函数的性能？"
```

> **智能体会被自动发现**：重启服务后，`AgentManager.auto_discover_agents()` 会自动发现并注册你的新智能体。

---

## 11. 关键概念总结

### 11.1 核心抽象

| 概念 | 文件 | 作用 |
|------|------|------|
| `AgentManager` | `src/agents/__init__.py` | 智能体生命周期管理 |
| `BaseAgent` | `src/agents/common/base.py` | 智能体基类，定义接口 |
| `BaseContext` | `src/agents/common/context.py` | 配置管理，支持 UI 配置 |
| `BaseState` | `src/agents/common/state.py` | 工作流状态定义 |
| `Middleware` | `src/agents/common/middlewares/` | 请求/响应拦截和处理 |

### 11.2 LangGraph 核心概念

| 概念 | 说明 |
|------|------|
| `CompiledStateGraph` | 编译后的工作流图 |
| `create_agent()` | 创建 ReAct 模式的智能体 |
| `checkpointer` | 状态持久化，支持多轮对话 |
| `stream_mode="messages"` | 流式返回消息 |
| `interrupt()` | 触发人工审批中断 |

### 11.3 数据流

```
用户请求 
  → FastAPI 路由 
    → AgentManager.get_agent() 
      → agent.stream_messages() 
        → graph.astream() 
          → 中间件链处理 
            → LLM 调用 / 工具调用 
          → 流式返回 
        → SSE 响应 
      → 保存到数据库 
    → 前端接收
```

### 11.4 推荐学习路径

1. **第一阶段**：理解 `BaseAgent` 和 `BaseContext`
2. **第二阶段**：分析 `ChatbotAgent` 的实现
3. **第三阶段**：学习中间件机制
4. **第四阶段**：创建自己的简单 Agent
5. **第五阶段**：研究 `DeepAgent` 的多智能体协作

---

## 附录：常用链接

- [LangChain 文档](https://python.langchain.com/)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- [FastAPI 文档](https://fastapi.tiangolo.com/)
- [MCP 协议规范](https://modelcontextprotocol.io/)
