"""stdio MCP 只读入口；依赖按需加载，核心 CLI 无需安装 MCP。"""

from .service import InterfaceResponse, InterfaceService, InspectionRequest, ResearchDraftRequest, StoredJobRequest


def create_server(service: InterfaceService):
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.types import ToolAnnotations

    class StrictFastMCP(FastMCP):
        async def call_tool(self, name, arguments):
            # SDK 默认参数包装模型会忽略额外键并预解析 JSON 字符串；边界先拒绝。
            if not isinstance(arguments, dict) or set(arguments) != {"request"} or not isinstance(arguments["request"], dict):
                raise ToolError('INVALID_REQUEST: arguments 必须只包含 request 对象')
            return await super().call_tool(name, arguments)

        async def list_tools(self):
            tools = await super().list_tools()
            for tool in tools:
                tool.inputSchema["additionalProperties"] = False
            return tools

    server = StrictFastMCP("MD Research Agent", instructions=(
        "只读结构检查与有限规则研究草案；草案不是批准协议。"
        "工具不能提交模拟、批准协议、运行任意命令或写入工作区。"
    ))
    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)

    @server.tool(name="inspect_pdb", annotations=read_only)
    def inspect(request: InspectionRequest) -> InterfaceResponse:
        """检查 workspace 内 PDB；解析成功不代表体系已可模拟。"""
        return service.execute("inspect_pdb", request)

    @server.tool(name="research_draft", annotations=read_only)
    def research(request: ResearchDraftRequest) -> InterfaceResponse:
        """解析有限的中英文局部稳定性需求并列出待决科学设置。"""
        return service.execute("research_draft", request)

    if service.job_database is not None:
        @server.tool(name="stored_job", annotations=read_only)
        def stored_job(request: StoredJobRequest) -> InterfaceResponse:
            """读取持久任务快照；不轮询真实进程、不修改状态。"""
            return service.execute("stored_job", request)
    return server
