import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BOUNDS = [
    ("search_ticker", "max_results", 1, 10, {"query": "test"}),
    ("get_financials", "max_periods", 1, 8, {"ticker": "TCS"}),
    ("screen_stocks", "limit", 1, 30, {
        "filters": [{"metric": "pe", "op": "<", "value": 20}],
    }),
    ("get_price_history", "max_rows", 5, 200, {"ticker": "TCS"}),
    ("detect_trend", "lookback_days", 20, 250, {"ticker": "TCS"}),
    ("get_news", "days", 1, 60, {"ticker": "TCS"}),
    ("get_news", "max_items", 1, 25, {"ticker": "TCS"}),
    ("search_filings", "limit", 1, 15, {"ticker": "AAPL"}),
    ("get_filing_section", "max_chars", 1000, 20000, {"filing_id": "1|0000000000-00-000000|doc"}),
]

TEST_SERVER = """
from stock_mcp.server import mcp

def success(**kwargs):
    return {"accepted": True}

async def async_success(**kwargs):
    return {"accepted": True}

for tool in mcp._tool_manager.list_tools():
    tool.fn = async_success if tool.is_async else success

mcp.run()
"""


def _result_text(result) -> str:
    return "\n".join(getattr(item, "text", "") for item in result.content)


def test_mcp_client_schema_and_integer_boundaries():
    async def exercise_server():
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-c",
                f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})\n"
                + TEST_SERVER,
            ],
            cwd=str(Path(__file__).resolve().parents[1]),
        )
        async with stdio_client(params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                await client.initialize()
                tools = {tool.name: tool for tool in (await client.list_tools()).tools}

                for name, field, minimum, maximum, base_args in BOUNDS:
                    property_schema = tools[name].inputSchema["properties"][field]
                    assert property_schema["minimum"] == minimum
                    assert property_schema["maximum"] == maximum

                    for invalid, constraint in (
                        (minimum - 1, "greater than or equal to"),
                        (maximum + 1, "less than or equal to"),
                    ):
                        response = await client.call_tool(
                            name, {**base_args, field: invalid}
                        )
                        assert response.isError
                        error_text = _result_text(response)
                        assert field in error_text
                        assert constraint in error_text

                    for boundary in (minimum, maximum):
                        response = await client.call_tool(
                            name, {**base_args, field: boundary}
                        )
                        assert not response.isError
                        assert '"accepted": true' in _result_text(response)

                offset_schema = tools["get_filing_section"].inputSchema["properties"]["offset"]
                assert offset_schema["minimum"] == 0
                assert "maximum" not in offset_schema
                invalid_offset = await client.call_tool(
                    "get_filing_section",
                    {"filing_id": "1|0000000000-00-000000|doc", "offset": -1},
                )
                assert invalid_offset.isError
                assert "offset" in _result_text(invalid_offset)
                for offset in (0, 10**9):
                    valid_offset = await client.call_tool(
                        "get_filing_section",
                        {"filing_id": "1|0000000000-00-000000|doc", "offset": offset},
                    )
                    assert not valid_offset.isError

    asyncio.run(exercise_server())
