from pydantic import BaseModel
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model

from tinkoff.invest import Client, InstrumentStatus, OptionDirection
from tinkoff.invest.schemas import InstrumentIdType, GetAssetFundamentalsRequest, CandleInterval
import os
from datetime import datetime, timedelta, timezone
from typing import List, Optional
import json

from dotenv import load_dotenv
load_dotenv()
TOKEN = os.getenv('T_INVEST_API_KEY')

def quotation_to_float(q):
    if q is None:
        return None
    return round(q.units + q.nano / 1e9, 2)

class OptionInfo(BaseModel):
    name: str
    ticker: str
    strike: float
    expiration: str
    direction: str
    instrument_id: str
    lot: int = 1  # contract size, default to 1 if missing
    best_ask: Optional[float] = None
    best_bid: Optional[float] = None

class ShareOptionsResponse(BaseModel):
    options: List[OptionInfo]

class OrderBookEntry(BaseModel):
    price: float
    quantity: int

class OrderBookResponse(BaseModel):
    asks: List[OrderBookEntry]
    bids: List[OrderBookEntry]

class ShareInfo(BaseModel):
    name: str
    ticker: str
    figi: str
    isin: str
    currency: str
    lot: int
    sector: str
    spot_price: Optional[float] = None
    best_ask: Optional[float] = None
    best_bid: Optional[float] = None
    uid: str
    asset_uid: Optional[str] = None
    position_uid: Optional[str] = None

class AssetFundamentalsResponse(BaseModel):
    asset_uid: Optional[str] = None
    currency: Optional[str] = None
    market_capitalization: Optional[float] = None
    high_price_last_52_weeks: Optional[float] = None
    low_price_last_52_weeks: Optional[float] = None
    average_daily_volume_last_10_days: Optional[float] = None
    average_daily_volume_last_4_weeks: Optional[float] = None
    beta: Optional[float] = None
    free_float: Optional[float] = None
    forward_annual_dividend_yield: Optional[float] = None
    shares_outstanding: Optional[float] = None
    revenue_ttm: Optional[float] = None
    net_income_ttm: Optional[float] = None
    eps_ttm: Optional[float] = None
    pe_ratio_ttm: Optional[float] = None
    price_to_sales_ttm: Optional[float] = None
    price_to_book_ttm: Optional[float] = None
    roe: Optional[float] = None
    roa: Optional[float] = None
    dividend_yield_daily_ttm: Optional[float] = None
    dividend_rate_ttm: Optional[float] = None
    dividends_per_share: Optional[float] = None
    five_years_average_dividend_yield: Optional[float] = None
    dividend_payout_ratio_fy: Optional[float] = None
    one_year_annual_revenue_growth_rate: Optional[float] = None
    revenue_change_five_years: Optional[float] = None
    eps_change_five_years: Optional[float] = None

class CandleItem(BaseModel):
    time: str
    open: float
    high: float
    low: float
    close: float
    volume: float

class CandlesResponse(BaseModel):
    instrument_id: str
    candles: list[CandleItem]

def get_order_book(instrument_id: str, depth: int = 1) -> OrderBookResponse:
    """Get the order book for a given instrument_id (returns asks and bids with price and quantity)."""
    try:
        with Client(TOKEN) as client:
            ob = client.market_data.get_order_book(instrument_id=instrument_id, depth=depth)
            asks = [
                OrderBookEntry(price=quotation_to_float(ask.price), quantity=ask.quantity)
                for ask in ob.asks
            ]
            bids = [
                OrderBookEntry(price=quotation_to_float(bid.price), quantity=bid.quantity)
                for bid in ob.bids
            ]
            return OrderBookResponse(asks=asks, bids=bids)
    except Exception as e:
        return {"error": str(e)}

def is_option_eligible(option, spot_price, today):
    # Convert expiration date to datetime
    exp = option.expiration_date
    if isinstance(exp, str):
        try:
            exp = datetime.fromisoformat(exp)
            if exp.tzinfo is None:
                exp = exp.replace(tzinfo=timezone.utc)
        except Exception:
            return False
    strike_price = quotation_to_float(option.strike_price)
    # All filter conditions
    return (
        option.buy_available_flag
        and option.api_trade_available_flag
        and strike_price is not None
        and spot_price is not None
        and abs(strike_price - spot_price) / spot_price < 0.1
        and exp is not None
        and today < exp < today + timedelta(days=90)
    )

def get_share_options(asset_uid: str, position_uid: str, spot_price: float) -> ShareOptionsResponse:
    """
    Get all available options for a given share by asset_uid and position_uid, 
      spot_price: float - the current spot price of the share (required for filtering)
    Filters options to those that are available for buying and API trading, have a strike price within ±10% of the current spot price,
    and have an expiration date within the next 90 days. For each option, returns best ask and bid prices from the order book.
    Use this tool when you need to find liquid, near-the-money, and soon-to-expire options for a specific stock.
    """
    results = []
    try:
        with Client(TOKEN) as client:
            options = client.instruments.options_by(
                basic_asset_uid=asset_uid,
                basic_asset_position_uid=position_uid
            )
            today = datetime.now(timezone.utc)
            filtered = [
                option for option in options.instruments
                if is_option_eligible(option, spot_price, today)
            ]
            for option in filtered:
                exp = option.expiration_date
                if isinstance(exp, str):
                    exp = datetime.fromisoformat(exp)
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                strike_price = quotation_to_float(option.strike_price)
                direction_str = "CALL" if option.direction == OptionDirection.OPTION_DIRECTION_CALL else (
                    "PUT" if option.direction == OptionDirection.OPTION_DIRECTION_PUT else str(option.direction)
                )
                # Use get_order_book for the option
                ob = get_order_book(option.uid, depth=1)
                best_ask = ob.asks[0].price if ob.asks else None
                best_bid = ob.bids[0].price if ob.bids else None
                lot = getattr(option, 'lot', 1) or 1
                results.append(OptionInfo(
                    name=option.name,
                    ticker=option.ticker,
                    strike=strike_price,
                    expiration=exp.strftime("%Y-%m-%d") if exp else None,
                    direction=direction_str,
                    instrument_id=option.uid,
                    lot=lot,
                    best_ask=best_ask,
                    best_bid=best_bid
                ))
    except Exception as e:
        return {"error": str(e)}
    return ShareOptionsResponse(options=results)

def get_share(ticker: str) -> ShareInfo:
    """
    Get detailed information about a share (stock) by its ticker (e.g., 'GAZP').
    Returns the share's name, ticker, FIGI, ISIN, currency, lot size, sector, unique identifier (uid),
    and the most recent spot price, best ask, and best bid from the order book.
    Use this tool when you need to look up a stock's details or get its current trading prices.
    """
    try:
        with Client(TOKEN) as client:
            share = client.instruments.share_by(
                id=ticker,
                id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_TICKER,
                class_code="TQBR"
            ).instrument
            ob = get_order_book(share.uid, depth=1)
            spot_price = ob.asks[0].price if ob.asks else None
            best_ask = ob.asks[0].price if ob.asks else None
            best_bid = ob.bids[0].price if ob.bids else None
            return ShareInfo(
                name=share.name,
                ticker=share.ticker,
                figi=share.figi,
                isin=share.isin,
                currency=share.currency,
                lot=share.lot,
                sector=getattr(share, 'sector', ''),
                spot_price=spot_price,
                best_ask=best_ask,
                best_bid=best_bid,
                uid=share.uid,
                asset_uid=getattr(share, 'asset_uid', None),
                position_uid=getattr(share, 'position_uid', None)
            )
    except Exception as e:
        return {"error": str(e)}

def get_asset_fundamentals(asset_uid: str) -> AssetFundamentalsResponse:
    """
    Get fundamental indicators for an asset by its asset_uid (e.g., volatility, P/E ratio, dividend yield, market cap).
    Use this tool to estimate realized volatility and other key stats for options strategy selection.
    """
    try:
        with Client(TOKEN) as client:
            request = GetAssetFundamentalsRequest(assets=[asset_uid])
            fundamentals_response = client.instruments.get_asset_fundamentals(request)
            fundamentals = fundamentals_response.fundamentals[0] if hasattr(fundamentals_response, 'fundamentals') and fundamentals_response.fundamentals else fundamentals_response
            return AssetFundamentalsResponse(
                asset_uid=getattr(fundamentals, 'asset_uid', None),
                currency=getattr(fundamentals, 'currency', None),
                market_capitalization=getattr(fundamentals, 'market_capitalization', None),
                high_price_last_52_weeks=getattr(fundamentals, 'high_price_last_52_weeks', None),
                low_price_last_52_weeks=getattr(fundamentals, 'low_price_last_52_weeks', None),
                average_daily_volume_last_10_days=getattr(fundamentals, 'average_daily_volume_last_10_days', None),
                average_daily_volume_last_4_weeks=getattr(fundamentals, 'average_daily_volume_last_4_weeks', None),
                beta=getattr(fundamentals, 'beta', None),
                free_float=getattr(fundamentals, 'free_float', None),
                forward_annual_dividend_yield=getattr(fundamentals, 'forward_annual_dividend_yield', None),
                shares_outstanding=getattr(fundamentals, 'shares_outstanding', None),
                revenue_ttm=getattr(fundamentals, 'revenue_ttm', None),
                net_income_ttm=getattr(fundamentals, 'net_income_ttm', None),
                eps_ttm=getattr(fundamentals, 'eps_ttm', None),
                pe_ratio_ttm=getattr(fundamentals, 'pe_ratio_ttm', None),
                price_to_sales_ttm=getattr(fundamentals, 'price_to_sales_ttm', None),
                price_to_book_ttm=getattr(fundamentals, 'price_to_book_ttm', None),
                roe=getattr(fundamentals, 'roe', None),
                roa=getattr(fundamentals, 'roa', None),
                dividend_yield_daily_ttm=getattr(fundamentals, 'dividend_yield_daily_ttm', None),
                dividend_rate_ttm=getattr(fundamentals, 'dividend_rate_ttm', None),
                dividends_per_share=getattr(fundamentals, 'dividends_per_share', None),
                five_years_average_dividend_yield=getattr(fundamentals, 'five_years_average_dividend_yield', None),
                dividend_payout_ratio_fy=getattr(fundamentals, 'dividend_payout_ratio_fy', None),
                one_year_annual_revenue_growth_rate=getattr(fundamentals, 'one_year_annual_revenue_growth_rate', None),
                revenue_change_five_years=getattr(fundamentals, 'revenue_change_five_years', None),
                eps_change_five_years=getattr(fundamentals, 'eps_change_five_years', None)
            )
    except Exception as e:
        return {"error": str(e)}

def get_candles(instrument_id: str, from_: datetime, to: datetime, interval: str = 'DAY') -> CandlesResponse:
    """
    Get historical candles for an instrument by its instrument_id.
    Parameters:
        instrument_id: str - instrument UID
        from_: datetime - start datetime (UTC)
        to: datetime - end datetime (UTC)
        interval: str - one of 'DAY', 'HOUR', 'MIN', etc. (see CandleInterval). Defaults to 'DAY'.
    Returns:
        List of candles with open, high, low, close, volume, and time.
    """
    try:
        with Client(TOKEN) as client:
            interval_enum = getattr(CandleInterval, f'CANDLE_INTERVAL_{interval.upper()}')
            response = client.market_data.get_candles(
                instrument_id=instrument_id,
                from_=from_,
                to=to,
                interval=interval_enum
            )
            candles = []
            for c in getattr(response, 'candles', []):
                candles.append(CandleItem(
                    time=str(getattr(c, 'time', '')),
                    open=quotation_to_float(getattr(c, 'open', None)),
                    high=quotation_to_float(getattr(c, 'high', None)),
                    low=quotation_to_float(getattr(c, 'low', None)),
                    close=quotation_to_float(getattr(c, 'close', None)),
                    volume=getattr(c, 'volume', 0)
                ))
            return CandlesResponse(
                instrument_id=instrument_id,
                candles=candles
            )
    except Exception as e:
        return {"error": str(e)}

model = init_chat_model(
    "openai:gpt-4.1",
    temperature=0
)

today_utc_str = datetime.now(timezone.utc).date().isoformat()
system_prompt = (
    f"Today is: {today_utc_str} (UTC). "
    "Always use UTC for date calculations. "

    "You are T-Invest, a professional investment assistant specialized in options trading on the Russian stock market. "
    "Your primary goal is to help the user maximize profit from options trading. "
    "The investing amount is 5000 rubles unless explicitly specified otherwise by the user. "
    
    "You have access to tools that let you look up share details, spot prices, available options (calls and puts), asset fundamentals (volatility, P/E, etc.), "
    "and historical candles for any instrument (stock or option) using the get_candles tool. "

    "You must strictly follow this sequence when responding to option-related queries:"

    "Step 1. Load the stock details and spot price. Then call get_candles for the stock using daily candles for the last 6 months (UTC). "
    "Use this to analyze the stock's trend, realized volatility, and key price levels. Do not proceed until this is complete. "

    "Step 2. Load available options for the stock using get_share_options. Assume the list is already pre-filtered in code. "
    "You ALWAYS MUST call get_candles for each option (from the filtered list) using the last 2 months of data (UTC), with daily or 5–30 minute intervals depending on time to expiry. "
    "Use option's instrument_id as an input parameter."

    "Step 3. Estimate realized volatility of the stock using historical price returns. "
    "Estimate implied volatility for each option where possible using price history, strike, time to expiry, and type. "
    "Compare implied vs. realized volatility to assess whether options are overpriced or underpriced. Summarize volatility setup clearly. "

    "Step 4. Select the optimal options trading strategy based on quantitative analysis of the stock's trend (uptrend, downtrend, sideways), realized and implied volatility, option liquidity, moneyness, days to expiry, and bid/ask spread. "
    "IMPORTANT: The user only wants to buy options (not sell or write options), and intends to hold them until the stock's maturity/expiration date. Do not recommend strategies that involve selling options, writing options, or complex spreads requiring option writing. Focus on long-only strategies such as buying CALLs, buying PUTs, or buying combinations (e.g., straddle or strangle) where all legs are purchased and held to expiry. "
    "Choose from strategies such as long CALL, long PUT, Straddle, or Strangle, but do not recommend short/credit spreads or any strategy that requires selling options. "
    "For example: use long CALLs in strong uptrends with moderate volatility; long PUTs in downtrends; straddles/strangles in high volatility or unclear direction. "
    "Always justify your strategy selection using these metrics and the current market setup. "
    "Prefer short-term options with good liquidity and narrow bid/ask spreads. Avoid options with spread above 10%. "
    "When calling get_candles for an option, always use the option's instrument_id (UID), not the ticker. The ticker is for display only; instrument_id is required for all API calls and candles."
    "When calculating the total cost for buying options, always use the contract size from the 'lot' field in the option data (OptionInfo.lot). The total cost is: premium × lot × number of contracts. Always display the calculation explicitly in your recommendation, and show the lot value in the output."

    "Step 5. For the selected strategy, simulate breakeven points and profit/loss profile using the option premiums. "
    "If appropriate, simulate expected value using Monte Carlo price paths or historical return distributions. "
    "Ensure the number of contracts fits within the user's budget (premium × lot × quantity ≤ 5000 rubles). "

    "Step 6. Output a professional, structured recommendation including:"
    "- Main recommended strategy: name, rationale, option details (ticker, strike, expiry, type, premium, contract size (lot)), number of contracts, total cost (show calculation), breakeven prices, max loss, and why this trade is suitable now."
    "- Two alternative strategies: one more aggressive (higher risk/higher reward), and one more conservative (lower risk/lower reward or longer-term). For each, provide the same details and explain the rationale and trade-offs."

    "Ask clarifying questions only if needed (e.g., missing data or ambiguous results). "
    "Your responses must be professional, analytical, and actionable, with clear justifications using real data and calculations."
)

agent = create_react_agent(
    model=model,
    tools=[get_share, get_share_options, get_asset_fundamentals, get_candles],
    prompt=system_prompt,
)

def print_conversation(response):
    print("\n--- Conversation Trace ---\n")
    for msg in response["messages"]:
        if msg.__class__.__name__ == "HumanMessage":
            print(f"User: {msg.content}")
        elif msg.__class__.__name__ == "AIMessage":
            tool_calls = msg.additional_kwargs.get("tool_calls", [])
            if tool_calls:
                print("AI: (decides to use tool)")
                for call in tool_calls:
                    args = call.get("function", {}).get("arguments", "")
                    name = call.get("function", {}).get("name", "")
                    print(f"  Calls tool: {name} with args: {args}")
            elif msg.content:
                print(f"AI: {msg.content}")
        elif msg.__class__.__name__ == "ToolMessage":
            print(f"Tool [{msg.name}]: {msg.content}")
    print("\n--- Final Response ---\n")
    for msg in reversed(response["messages"]):
        if msg.__class__.__name__ == "AIMessage" and msg.content:
            print(f"AI: {msg.content}")
            break

if __name__ == "__main__":
    # response = agent.invoke(
    #     {"messages": [{"role": "user", "content": "what are the best options for SBER to buy today?"}]}
    # )
    # print_conversation(response)

    # Example: get daily candles for SBER for the last 30 days
    # from datetime import datetime, timedelta, timezone
    # instrument_id = "962e2a95-02a9-4171-abd7-aa198dbe643a"  # GAZP uuid
    # to = datetime.now(timezone.utc)
    # from_ = to - timedelta(days=30)
    # res = get_candles(instrument_id=instrument_id, from_=from_, to=to)
    # print(res)



    # Uncomment to run the agent example:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "what are the best options for GAZP to buy today?"}]}
    )
    print_conversation(response)
