# stock-research-mcp

[![M8ven Score](https://m8ven.ai/badge/mcp/farmanmohd124-stock-research-mcp-server-7z3dzc?v=bd8fd823de8d08796871a16e4f34fe00)](https://m8ven.ai/mcp/farmanmohd124-stock-research-mcp-server-7z3dzc?s=readme)


An MCP server that gives Claude live, citable stock-research tools for Indian (NSE/BSE) and US markets.

**No LLM API key needed.** The server only fetches and computes data. The LLM runs in the client
(Claude Desktop / Claude Code / your own agent), and uses the user's own account.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                   # First setup only; do not overwrite an existing .env
# Windows PowerShell (only if .env does not exist):
# if (!(Test-Path .env)) { Copy-Item .env.example .env }
# Set SEC_USER_AGENT="Your Name email@example.com" in .env (needed for SEC filings)
pytest                                                 # offline unit tests
```

From a source checkout, the server loads `.env` from the project root at startup, even when launched from another working directory. For an installed package, put the `.env` in the launch working directory or configure the variables in the MCP client's `env`. Set `SEC_USER_AGENT` to your real contact in the exact format `Your Name email@example.com`; SEC EDGAR requires a descriptive User-Agent. Restart the server after changing `.env`. An explicitly configured process environment value takes precedence.

The local database defaults to `~/.stock_mcp/stock.db` (`%USERPROFILE%\.stock_mcp\stock.db` on Windows). Set `STOCK_MCP_DB` in `.env` or the client environment to use another file.

## Run and test

Install this checkout for local stdio use:

```bash
python -m pip install .
stock-research-mcp
```

After the package is published to PyPI, `uvx` can run it without a checkout:

```bash
uvx --from stock-research-mcp stock-research-mcp
```

For interactive testing from the source checkout:

```powershell
npx @modelcontextprotocol/inspector .\.venv\Scripts\python.exe -m stock_mcp.server
```

For Claude Desktop, add this under `mcpServers` in `claude_desktop_config.json`. The same server entry can go in the project-level `.cursor/mcp.json` for Cursor:

```json
{
  "mcpServers": {
    "stock-research": {
      "command": "stock-research-mcp",
      "args": [],
      "env": {
        "SEC_USER_AGENT": "Your Name email@example.com",
        "STOCK_MCP_DB": "~/.stock_mcp/stock.db"
      }
    }
  }
}
```

After the package is published, the client can use `uvx` instead:

```json
{
  "command": "uvx",
  "args": ["--from", "stock-research-mcp", "stock-research-mcp"],
  "env": {
    "SEC_USER_AGENT": "Your Name email@example.com",
    "STOCK_MCP_DB": "~/.stock_mcp/stock.db"
  }
}
```

Claude Code can use the checkout with `claude mcp add stock-research -- python -m stock_mcp.server`.

Try: *"Compare TCS and Infosys on valuation and risk"*, *"Screen NIFTY large caps for P/E < 25 and ROE > 15%"*,
*"Backtest a 50/200 SMA cross on HDFCBANK.NS"*.

## Tools

| Group | Tool | Notes |
|---|---|---|
| Market | `search_ticker`, `get_quote`, `get_price_history` | `exchange="NSE"/"BSE"` or use `.NS`/`.BO` suffixes |
| Fundamentals | `get_financials`, `get_key_ratios`, `compare_stocks`, `screen_stocks` | screen reports progress notifications |
| Technicals | `get_technical_indicators`, `detect_trend` | SMA/EMA, RSI, MACD, Bollinger |
| News/Filings | `get_news`, `search_filings`, `get_filing_section` | filings: SEC EDGAR (US only for now), paged reading |
| Portfolio | `add_to_watchlist`, `remove_from_watchlist`, `get_watchlist`, `record_holding`, `get_portfolio_summary`, `save_report` | SQLite at `~/.stock_mcp/stock.db` |
| Analysis | `calculate_risk_metrics`, `backtest_strategy` | beta vs ^NSEI / ^GSPC; SMA-cross and RSI strategies |

**Resources:** `watchlist://current`, `portfolio://holdings`, `report://{ticker}/{date}`
**Prompts:** `due_diligence`, `earnings_preview`, `compare`, `portfolio_review`

## Design rules

- Every result is `{data, source, as_of, ...}` so figures can be cited.
- Compact outputs (sampled history, `items` filter on statements, paged filing text).
- Read-only tools carry `readOnlyHint`; only portfolio writes are non-read-only (`remove_from_watchlist` is `destructiveHint`).
- Provider calls are cached and throttled; "not found" errors suggest corrections so the model can recover.
- News and filing text is flagged as untrusted (prompt-injection defence).
- Logs go to **stderr** only (stdout is the stdio protocol channel).
- No order execution. `record_holding` is a bookkeeping ledger.

## Known limits

- yfinance is unofficial and can break or return gaps; swap `providers.py` for a paid API without touching the tools.
- Ratio units are documented in each `units_note`; `dividend_yield` is a fraction (0.0149 = 1.49%) and `debt_to_equity` is percent-like (81.34 = 0.8134x).
- Portfolio totals are not FX-converted when holdings mix currencies.
- The optional streamable-HTTP transport has no authentication or per-user data isolation; use stdio for local use and do not expose HTTP to a network.
- Indian filings (BSE/NSE announcements) are not integrated yet.
- Not financial advice.

## Roadmap

1. Eval suite: ~30 questions with known answers, scored against plain Claude
2. Elicitation (ask NSE vs BSE when ambiguous; confirm before ledger writes)
3. Sampling-based filing summaries and news sentiment
4. BSE/NSE announcements as a filings source
5. Streamable HTTP + OAuth deployment (`MCP_TRANSPORT=streamable-http`)
