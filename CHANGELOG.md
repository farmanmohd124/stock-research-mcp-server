# Changelog

## 0.2.0 - 2026-12-11

- Make cache hits observable in server stderr logs and verify search/quote caching through an MCP client.
- Normalize `dividend_yield` to a fraction and clarify ratio units.
- Ensure technical indicators use the latest valid close.
- Clamp filing pagination offsets and unify invalid-ID errors.
- Return a friendly message when a filing is missing from SEC EDGAR.
- Load `.env` from the source project root at server startup.
- Add the `stock-research-mcp` stdio command and document local package/client setup.

This version is prepared locally and has not been published or deployed.
