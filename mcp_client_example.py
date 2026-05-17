"""Example MCP client — lists available tools and calls list_categories."""

import asyncio

from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport


async def main() -> None:
    async with Client(PythonStdioTransport("mcp_server.py")) as c:
        tools = await c.list_tools()
        print("Available tools:", [t.name for t in tools])

        result = await c.call_tool("list_categories", {})
        print("Categories:", result.data)


if __name__ == "__main__":
    asyncio.run(main())
