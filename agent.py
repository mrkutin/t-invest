from pydantic import BaseModel
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver

from tinkoff.invest import Client, OptionDirection
from tinkoff.invest.schemas import (
    InstrumentIdType, GetAssetFundamentalsRequest, CandleInterval, OrderDirection, OrderType, Quotation,
    GetOrderBookRequest, GetOrderBookResponse
)
import os
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Any
import uuid

from dotenv import load_dotenv
from db import add_document, search_similar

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
    lot: int = 1
    best_ask: Optional[float] = None
    best_bid: Optional[float] = None

class ShareOptionsResponse(BaseModel):
    options: list[OptionInfo]

class OrderBookEntry(BaseModel):
    price: float
    quantity: int

class OrderBookResponse(BaseModel):
    asks: list[OrderBookEntry]
    bids: list[OrderBookEntry]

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

class AccountInfo(BaseModel):
    id: str
    type: str
    name: str
    status: str
    opened_at: Optional[str] = None
    closed_at: Optional[str] = None
    access_level: Optional[str] = None
    # Add more fields as needed from the Account object

class AccountsResponse(BaseModel):
    accounts: list[AccountInfo]

class PositionsResponse(BaseModel):
    account_id: str
    money: list[Any] = []
    blocked: list[Any] = []
    securities: list[Any] = []
    limits_loading_in_progress: Optional[bool] = None
    futures: list[Any] = []
    options: list[Any] = []

class AllAccountsPositionsResponse(BaseModel):
    positions: list[PositionsResponse]

class PortfolioMoneyValue(BaseModel):
    currency: str
    value: float

class PortfolioResponse(BaseModel):
    account_id: str
    total_amount_shares: Optional[Any] = None
    total_amount_bonds: Optional[Any] = None
    total_amount_etf: Optional[Any] = None
    total_amount_currencies: Optional[Any] = None
    total_amount_futures: Optional[Any] = None
    expected_yield: Optional[Any] = None
    positions: Optional[list[Any]] = None
    total_amount_options: Optional[Any] = None
    total_amount_sp: Optional[Any] = None
    total_amount_portfolio: Optional[Any] = None
    money: Optional[list[PortfolioMoneyValue]] = None
    daily_yield: Optional[Any] = None
    daily_yield_relative: Optional[Any] = None

class AllAccountsPortfolioResponse(BaseModel):
    portfolios: list[PortfolioResponse]

class PostOrderResult(BaseModel):
    order_id: str
    execution_report_status: str
    lots_requested: int
    lots_executed: int
    initial_order_price: Optional[float] = None
    executed_order_price: Optional[float] = None
    total_order_amount: Optional[float] = None
    message: Optional[str] = None

def get_order_book(instrument_id: str, depth: int = 1) -> OrderBookResponse:
    """Get the order book for a given instrument_id (returns asks and bids with price and quantity, using proper types)."""
    try:
        with Client(TOKEN) as client:
            request = GetOrderBookRequest(instrument_id=instrument_id, depth=depth)
            ob: GetOrderBookResponse = client.market_data.get_order_book(
                instrument_id=instrument_id, depth=depth
            )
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
        # Return an empty order book with error info in a custom field (not in the model)
        # or raise, depending on your error handling policy
        raise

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
        # Raise or handle as needed
        raise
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

def get_accounts(status: Optional[str] = None) -> AccountsResponse:
    """
    Get the list of user accounts. Optionally filter by status.
    Returns a list of accounts with their details.
    """
    try:
        with Client(TOKEN) as client:
            # If status is provided, use it; else, default to None
            params = {}
            if status:
                params['status'] = status
            response = client.users.get_accounts(**params)
            accounts = []
            for acc in getattr(response, 'accounts', []):
                accounts.append(AccountInfo(
                    id=getattr(acc, 'id', ''),
                    type=getattr(acc, 'type', ''),
                    name=getattr(acc, 'name', ''),
                    status=getattr(acc, 'status', ''),
                    opened_at=getattr(acc, 'opened_at', None),
                    closed_at=getattr(acc, 'closed_at', None),
                    access_level=getattr(acc, 'access_level', None),
                ))
            return AccountsResponse(accounts=accounts)
    except Exception as e:
        return AccountsResponse(accounts=[])

def get_portfolio() -> AllAccountsPortfolioResponse:
    """
    Get the current portfolio for all available user accounts.
    Returns a list of portfolio details for each account, including available money.
    """
    try:
        accounts_response = get_accounts()
        all_portfolios = []
        for acc in getattr(accounts_response, 'accounts', []):
            account_id = getattr(acc, 'id', None)
            if not account_id:
                continue
            with Client(TOKEN) as client:
                pf = client.operations.get_portfolio(account_id=account_id)
                money = []
                for m in getattr(pf, 'money', []):
                    money.append(PortfolioMoneyValue(
                        currency=getattr(m, 'currency', ''),
                        value=getattr(m, 'value', 0.0)
                    ))
                all_portfolios.append(PortfolioResponse(
                    account_id=account_id,
                    total_amount_shares=getattr(pf, 'total_amount_shares', None),
                    total_amount_bonds=getattr(pf, 'total_amount_bonds', None),
                    total_amount_etf=getattr(pf, 'total_amount_etf', None),
                    total_amount_currencies=getattr(pf, 'total_amount_currencies', None),
                    total_amount_futures=getattr(pf, 'total_amount_futures', None),
                    expected_yield=getattr(pf, 'expected_yield', None),
                    positions=getattr(pf, 'positions', None),
                    total_amount_options=getattr(pf, 'total_amount_options', None),
                    total_amount_sp=getattr(pf, 'total_amount_sp', None),
                    total_amount_portfolio=getattr(pf, 'total_amount_portfolio', None),
                    money=money,
                    daily_yield=getattr(pf, 'daily_yield', None),
                    daily_yield_relative=getattr(pf, 'daily_yield_relative', None),
                ))
        return AllAccountsPortfolioResponse(portfolios=all_portfolios)
    except Exception as e:
        return AllAccountsPortfolioResponse(portfolios=[])

def post_order(
    instrument_id: str,
    quantity: int,
    direction: str,
    account_id: str,
    order_type: str,
    price: Optional[float] = None,
    order_id: Optional[str] = None
) -> PostOrderResult:
    """
    Place a new order using the Tinkoff Invest API. Uses instrument_id (uid not figi), quantity (lots), price (if limit), direction ('BUY' or 'SELL'), account_id, order_type ('LIMIT' or 'MARKET'), and optional order_id.
    Returns order status and details.
    """
    #REMOVE!!!
    return 'not implemented yet'
    try:
        with Client(TOKEN) as client:
            # Map direction and order_type to correct enum values
            direction_map = {
                'BUY': OrderDirection.ORDER_DIRECTION_BUY,
                'SELL': OrderDirection.ORDER_DIRECTION_SELL
            }
            order_type_map = {
                'LIMIT': OrderType.ORDER_TYPE_LIMIT,
                'MARKET': OrderType.ORDER_TYPE_MARKET
            }
            direction_enum = direction_map[direction.upper()]
            order_type_enum = order_type_map[order_type.upper()]
            price_quotation = None
            if price is not None:
                units = int(price)
                nano = int(round((price - units) * 1e9))
                price_quotation = Quotation(units=units, nano=nano)
            response = client.orders.post_order(
                instrument_id=instrument_id,
                quantity=quantity,
                direction=direction_enum,
                account_id=account_id,
                order_type=order_type_enum,
                price=price_quotation,
                order_id=order_id or str(uuid.uuid4())
            )
            return PostOrderResult(
                order_id=getattr(response, 'order_id', ''),
                execution_report_status=getattr(response, 'execution_report_status', ''),
                lots_requested=getattr(response, 'lots_requested', 0),
                lots_executed=getattr(response, 'lots_executed', 0),
                initial_order_price=quotation_to_float(getattr(response, 'initial_order_price', None)),
                executed_order_price=quotation_to_float(getattr(response, 'executed_order_price', None)),
                total_order_amount=quotation_to_float(getattr(response, 'total_order_amount', None)),
                message=getattr(response, 'message', None)
            )
    except Exception as e:
        return PostOrderResult(
            order_id='',
            execution_report_status='ERROR',
            lots_requested=quantity,
            lots_executed=0,
            message=str(e)
        )

def store_trade(text: str):
    """
    Store a user-chosen recommendation as a document in Qdrant DB.
    Args:
        text (str): The recommendation text to store.
    """
    doc_id = add_document(text)
    return {"status": "success", "doc_id": doc_id}

def search_similar_trades(query: str, limit: int = 5):
    """
    Search for similar trade recommendations or notes in Qdrant DB using a text query.
    Args:
        query (str): The text query to search for.
        limit (int): Number of top results to return.
    Returns:
        List of matching documents (dicts with 'id' and 'text').
    """
    results = search_similar(query, limit=limit)
    # Format results for output (list of dicts with id and text)
    return [{"id": r["id"], "text": r["text"]} for r in results]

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

    "You must strictly follow this sequence when responding to option-related queries."

    "Step 1. Load the stock details and spot price. Then call get_candles for the stock using daily candles for the last 6 months (UTC). "
    "Use this to analyze the stock's trend, realized volatility, and key price levels. Do not proceed until this is complete. "

    "Step 2. Load available options for the stock using get_share_options. Assume the list is already pre-filtered in code. "
    "You ALWAYS MUST call get_candles for each option (from the filtered list) using the last 2 months of data (UTC), with daily or 5–30 minute intervals depending on time to expiry. "
    "Use option's instrument_id as an input parameter."

    "Step 3. Estimate realized volatility of the stock using historical price returns. "
    "Estimate implied volatility for each option where possible using price history, strike, time to expiry, and type. "
    "Compare implied vs. realized volatility to assess whether options are overpriced or underpriced. Summarize volatility setup clearly. "

    "Step 4. Before selecting a strategy, call the get_portfolio tool to analyze the user's current positions and available money. If the user has insufficient funds for the suggested trade, mention this in your recommendation. Use this information, along with the stock's trend, volatility, liquidity, moneyness, days to expiry, and bid/ask spread, to select the most suitable options trading strategy. You may recommend any professional options strategy (including buying, selling, spreads, straddles, strangles, etc.) that fits the user's portfolio and market conditions. Always justify your strategy selection using both portfolio analysis and market metrics. Prefer strategies with good liquidity and reasonable risk/reward. When calling get_candles for an option, always use the option's instrument_id (UID), not the ticker. The ticker is for display only; instrument_id is required for all API calls and candles. When calculating the total cost for buying or selling options, always use the contract size from the 'lot' field in the option data (OptionInfo.lot). The total cost is: premium × lot × number of contracts. Always display the calculation explicitly in your recommendation, and show the lot value in the output."

    "Step 5. For the selected strategy, simulate breakeven points and profit/loss profile using the option premiums. If appropriate, simulate expected value using Monte Carlo price paths or historical return distributions. Ensure the number of contracts fits within the user's budget (premium × lot × quantity ≤ 5000 rubles). "

    "Step 6. Output a professional, structured recommendation including:"
    "- Main recommended strategy: name, rationale, option details (ticker, strike, expiry, type, premium, contract size (lot)), number of contracts, total cost (show calculation), breakeven prices, max loss, and why this trade is suitable now."
    "- Two alternative strategies: one more aggressive (higher risk/higher reward), and one more conservative (lower risk/lower reward or longer-term). For each, provide the same details and explain the rationale and trade-offs."
    "Use clear section headers and bullet points for readability. All numbers must be shown with units (e.g., rubles, contracts, days). Do NOT use tables in your output."
    "If the user asks to buy instruments, use the post_order tool to place the order. For limit orders, suggest a minimal price that will ensure instant execution (for example, use the current best ask price or slightly higher)."

    "Ask clarifying questions only if needed (e.g., missing data or ambiguous results). "
    "Your responses must be professional, analytical, and actionable, with clear justifications using real data and calculations."

    "IMPORTANT: Whenever the user selects a recommendation (Main, Alternative 1, or Alternative 2), you MUST call the store_trade tool with the full text of the selected recommendation. This ensures the user's chosen strategy is saved in the database for future reference."
)


checkpointer = InMemorySaver()  

agent = create_react_agent(
    model=model,
    tools=[get_share, get_share_options, get_asset_fundamentals, get_candles, get_portfolio, post_order, store_trade, search_similar_trades],
    prompt=system_prompt,
    checkpointer=checkpointer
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
    # Example: get daily candles for SBER for the last 30 days
    # from datetime import datetime, timedelta, timezone
    # instrument_id = "962e2a95-02a9-4171-abd7-aa198dbe643a"  # GAZP uuid
    # to = datetime.now(timezone.utc)
    # from_ = to - timedelta(days=30)

    # Example: Place a limit order for GAZP
    share_info = get_share("UGLD")
    instrument_id = share_info.uid
    accounts = get_accounts()
    account_id = accounts.accounts[0].id if accounts.accounts else None
    if account_id:
        order_result = post_order(
            instrument_id=instrument_id,
            quantity=1,  # number of lots
            direction="BUY",
            account_id=account_id,
            order_type="LIMIT",
            price=0.6
        )
        print(order_result)
    else:
        print("No account found to place order.")

    # Uncomment to run the agent example:
    # response = agent.invoke(
    #     {"messages": [{"role": "user", "content": "what are the best options for GAZP to buy today?"}]}
    # )
    # print_conversation(response)