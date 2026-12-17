from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


ROOT = Path(__file__).resolve().parents[1]


async def _session_check():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "matagent.mcp_server"],
        cwd=str(ROOT),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            names = {tool.name for tool in tools.tools}
            result = await session.call_tool(
                "structure_info", {"cif": "structures/Cu.cif"}
            )
            return names, result


def test_mcp_tools_list_and_call():
    names, result = asyncio.run(_session_check())
    assert {"structure_info", "predict_adsorption", "rag_search"} <= names
    assert not result.is_error
    assert "Cu" in result.content[0].text
