import asyncio
import json
import sys
import time
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CACHE_SERVER = """
import time
from types import SimpleNamespace

from stock_mcp import providers as P
from stock_mcp.server import mcp

def search(query, max_results):
    time.sleep(0.35)
    return SimpleNamespace(quotes=[{
        "symbol": "TEST", "longname": "Test Company", "quoteType": "EQUITY"
    }])

class Ticker:
    @property
    def fast_info(self):
        time.sleep(0.35)
        return {
            "last_price": 123.0, "previous_close": 120.0, "open": 121.0,
            "day_high": 124.0, "day_low": 120.0, "last_volume": 1000,
            "year_high": 130.0, "year_low": 90.0, "market_cap": 1000000,
            "currency": "USD", "exchange": "NYSE",
        }

P.yf.Search = search
P.yf.Ticker = lambda symbol: Ticker()
mcp.run()
"""

REGRESSION_SERVER = """
import numpy as np
import pandas as pd
import httpx

from stock_mcp import news_filings, providers as P
from stock_mcp.server import mcp

def fetch_info(symbol):
    dividend_yield = 1.49 if symbol == "PCT" else 0.0149
    return {"dividendYield": dividend_yield, "debtToEquity": 81.34}

def fetch_history(symbol, period, interval):
    close = np.linspace(100.0, 150.0, 100)
    close[-1] = np.nan
    return pd.DataFrame(
        {"Close": close},
        index=pd.bdate_range("2025-01-01", periods=len(close)),
    )

def fetch_doc(url):
    if "missing" in url:
        request = httpx.Request("GET", url)
        response = httpx.Response(404, request=request)
        raise httpx.HTTPStatusError("404", request=request, response=response)
    return "x" * 100

P.fetch_info = fetch_info
P.fetch_history = fetch_history
news_filings._fetch_doc = fetch_doc
news_filings.extract_section = lambda text, section: text
mcp.run()
"""


def _text(result) -> str:
    return "\n".join(getattr(item, "text", "") for item in result.content)


async def _connect(server_code: str):
    params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            f"import sys; sys.path.insert(0, {str(PROJECT_ROOT / 'src')!r})\n"
            + server_code,
        ],
        cwd=str(PROJECT_ROOT),
    )
    return stdio_client(params)


def test_mcp_client_observes_provider_cache_hits_for_search_and_quote():
    async def exercise():
        async with await _connect(CACHE_SERVER) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                await client.initialize()
                for tool_name, args in (
                    ("search_ticker", {"query": "cache-test", "max_results": 3}),
                    ("get_quote", {"ticker": "TEST"}),
                ):
                    timings = []
                    results = []
                    for _ in range(2):
                        started = time.perf_counter()
                        results.append(await client.call_tool(tool_name, args))
                        timings.append(time.perf_counter() - started)
                    assert not results[0].isError
                    assert not results[1].isError
                    assert timings[1] < timings[0] * 0.75

    asyncio.run(exercise())


def test_mcp_client_ratio_technical_and_filing_regressions():
    async def exercise():
        async with await _connect(REGRESSION_SERVER) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as client:
                await client.initialize()

                ratio_results = []
                for ticker in ("PCT", "FRACTION"):
                    response = await client.call_tool("get_key_ratios", {"ticker": ticker})
                    assert not response.isError
                    ratio_results.append(json.loads(_text(response)))
                assert ratio_results[0]["data"]["dividend_yield"] == 0.0149
                assert ratio_results[1]["data"]["dividend_yield"] == 0.0149
                note = ratio_results[0]["units_note"]
                for field in (
                    "roe", "roa", "profit_margin", "operating_margin", "gross_margin",
                    "revenue_growth", "earnings_growth", "dividend_yield",
                ):
                    assert field in note
                assert "debt_to_equity is percent-like" in note
                assert "current_ratio" in note

                technical = await client.call_tool(
                    "get_technical_indicators",
                    {"ticker": "TEST", "indicators": ["rsi_14", "rsi_14"]},
                )
                assert not technical.isError
                technical_data = json.loads(_text(technical))["data"]["values"]
                assert technical_data["last_close"] == pytest.approx(149.49494949494948)
                assert technical_data["rsi_14"] is not None

                last_page = await client.call_tool(
                    "get_filing_section",
                    {
                        "filing_id": "1|0000000000-00-000000|valid.htm",
                        "section": "business",
                        "offset": 80,
                        "max_chars": 1000,
                    },
                )
                assert not last_page.isError
                page_data = json.loads(_text(last_page))["data"]
                assert page_data["has_more"] is False
                assert page_data["next_offset"] == page_data["section_total_chars"] == 100

                beyond_end = await client.call_tool(
                    "get_filing_section",
                    {
                        "filing_id": "1|0000000000-00-000000|valid.htm",
                        "section": "business",
                        "offset": 9999999,
                    },
                )
                assert not beyond_end.isError
                beyond_data = json.loads(_text(beyond_end))["data"]
                assert beyond_data["has_more"] is False
                assert beyond_data["next_offset"] == beyond_data["section_total_chars"] == 100

                invalid_message = "Invalid filing_id. Use the exact value from search_filings."
                for filing_id in (
                    "malformed",
                    "1|bad-accession|bad.htm",
                    "1|0000000000-00-000000|../secret.htm",
                ):
                    invalid = await client.call_tool(
                        "get_filing_section", {"filing_id": filing_id}
                    )
                    assert invalid.isError
                    assert invalid_message in _text(invalid)

                missing_id = "1|0000000000-00-000000|missing.htm"
                missing = await client.call_tool(
                    "get_filing_section", {"filing_id": missing_id}
                )
                assert missing.isError
                assert (
                    f"Filing not found on SEC EDGAR for filing_id '{missing_id}'."
                    in _text(missing)
                )
                assert "Re-run search_filings" in _text(missing)
                assert "404 Not Found" not in _text(missing)

    asyncio.run(exercise())
