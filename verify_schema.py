import asyncio
import json
import sys

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

EXPECTED = {
    "search_ticker": {"max_results": (1, 10)},
    "get_financials": {"max_periods": (1, 8)},
    "screen_stocks": {"limit": (1, 30)},
    "get_price_history": {"max_rows": (5, 200)},
    "detect_trend": {"lookback_days": (20, 250)},
    "get_news": {"days": (1, 60), "max_items": (1, 25)},
    "search_filings": {"limit": (1, 15)},
    "get_filing_section": {"max_chars": (1000, 20000)},
}


async def main():
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "stock_mcp.server"],
    )
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools = {tool.name: tool for tool in (await session.list_tools()).tools}
            ok = True
            for tool_name, properties in EXPECTED.items():
                schema = tools[tool_name].inputSchema["properties"]
                for property_name, (minimum, maximum) in properties.items():
                    property_schema = schema[property_name]
                    good = (
                        property_schema.get("minimum") == minimum
                        and property_schema.get("maximum") == maximum
                    )
                    ok &= good
                    print(
                        f"{'OK ' if good else 'BAD'} {tool_name}.{property_name}: "
                        f"minimum={property_schema.get('minimum')} "
                        f"maximum={property_schema.get('maximum')} "
                        f"(expected {minimum}/{maximum})"
                    )

            offset_schema = tools["get_filing_section"].inputSchema["properties"]["offset"]
            offset_good = offset_schema.get("minimum") == 0 and "maximum" not in offset_schema
            ok &= offset_good
            print(
                f"{'OK ' if offset_good else 'BAD'} get_filing_section.offset: "
                f"minimum={offset_schema.get('minimum')} "
                f"maximum={offset_schema.get('maximum')} (expected 0/no maximum)"
            )

            result = await session.call_tool(
                "search_ticker", {"query": "reliance", "max_results": 0}
            )
            rejected = result.isError
            error_text = result.content[0].text[:160] if result.content else ""
            print("search_ticker max_results=0 rejected:", rejected, "|", error_text)
            ok &= rejected
            print("\nALL CHECKS PASSED" if ok else "\nCHECKS FAILED")
            return 0 if ok else 1


raise SystemExit(asyncio.run(main()))
