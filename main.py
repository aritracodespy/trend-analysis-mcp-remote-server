from fastmcp import FastMCP
from fastmcp.server.auth.providers.jwt import JWTVerifier
import yfinance as yf
from typing import List, Literal, Optional
from utils import threaded_executor, get_stock_trend, ema
import os

# from dotenv import load_dotenv
# load_dotenv(verbose=False)

required_vars = ["JWT_PUBLIC_KEY", "JWT_ISSUER", "JWT_AUDIENCE"]
missing_vars = [var for var in required_vars if not os.getenv(var)]

if missing_vars:
    raise ValueError(f"Error: Missing required environment variables: {', '.join(missing_vars)}")

verifier = JWTVerifier(
    public_key=os.getenv("JWT_PUBLIC_KEY"),
    issuer=os.getenv("JWT_ISSUER"),
    audience=os.getenv("JWT_AUDIENCE"),
    algorithm=os.getenv("JWT_ALGORITHM", "HS256")
)


mcp = FastMCP(
    name="Nse Trend Analysis",
    auth=verifier
)

@mcp.tool
def get_stocks_trend_signals(
    symbol: Optional[str] = None,
    symbols: Optional[List[str]] = None,
    interval: Literal["5m", "15m", "1h", "1d"] = "1d",
    use_processes: bool = False,
    detailed: bool = False
) -> dict:
    """
    Analyzes market trends for Indian NSE stocks using a composite of technical indicators (EMA, RSI, ADX) and TradingView analysis.
    Provide a single 'symbol' or list of 'symbols'. 
    Returns a trend signal (BULLISH/BEARISH/NEUTRAL) with a confidence score (0 - 100),
    Heigher the score stronger trend (>60 is the real good trend). 
    Set 'detailed=True' to retrieve comprehensive fundamentals, technical snapshots, and current price action info. 
    Valid intervals are 5m, 15m, 1h, or 1d.
    """

    if symbols is not None:
        input_symbols = [s for s in symbols if isinstance(s, str) and s.strip()]
    elif symbol is not None and isinstance(symbol, str) and symbol.strip():
        input_symbols = [symbol.strip()]
    else:
        return {"trends": []}

    if not input_symbols:
        return {"trends": []}

    period_map = {"1d": "1y", "1h": "1mo", "15m": "5d", "5m": "5d"}
    period = period_map[interval]

    index = yf.Ticker("^NSEI").history(period=period, interval=interval).dropna().tail(300)

    index_features = {
        "close": index["Close"],
        "ema50": ema(index["Close"], 50).iloc[-1]
    }

    max_workers = min(10, max(3, len(input_symbols) // 5))

    trends = threaded_executor(
        get_stock_trend,
        input_symbols,
        max_workers=max_workers,
        use_processes=use_processes,
        index_features=index_features,
        interval=interval,
        period=period,
        detailed=detailed
    )
    return {"trends": trends}


if __name__ == "__main__":
    mcp.run(transport="streamable-http")