from pydantic import BaseModel
from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model

from dotenv import load_dotenv
load_dotenv()

from tinkoff.invest import Client, InstrumentStatus, OptionDirection
from tinkoff.invest.schemas import InstrumentIdType
import os
from datetime import datetime, timedelta, timezone
from typing import List, Optional
import json

def quotation_to_float(q):
    if q is None:
        return None
    return round(q.units + q.nano / 1e9, 2)

def get_weather(city: str) -> str:  
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

class WeatherResponse(BaseModel):
    conditions: str

class OptionInfo(BaseModel):
    name: str
    ticker: str
    strike: float
    expiration: str
    direction: str
    instrument_id: str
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

def get_order_book(instrument_id: str, depth: int = 1) -> OrderBookResponse:
    """Get the order book for a given instrument_id (returns asks and bids with price and quantity)."""
    TOKEN = os.getenv('T_INVEST_API_KEY')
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

# --- NEW TOOL ---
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

def get_share_options(ticker: str) -> ShareOptionsResponse:
    """Get all available options for a given share ticker (e.g., 'GAZP'), filtered by availability, strike proximity, and expiration window."""
    TOKEN = os.getenv('T_INVEST_API_KEY')
    results = []
    try:
        with Client(TOKEN) as client:
            share = client.instruments.share_by(
                id=ticker,
                id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_TICKER,
                class_code="TQBR"
            ).instrument
            gazp_uid = share.asset_uid
            gazp_position_uid = share.position_uid
            orderbook = client.market_data.get_order_book(instrument_id=share.uid, depth=1)
            spot_price = quotation_to_float(orderbook.last_price) or quotation_to_float(orderbook.close_price)
            options = client.instruments.options_by(
                basic_asset_uid=gazp_uid,
                basic_asset_position_uid=gazp_position_uid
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
                # Get order book for the option
                ob = client.market_data.get_order_book(instrument_id=option.uid, depth=1)
                best_ask = quotation_to_float(ob.asks[0].price) if ob.asks else None
                best_bid = quotation_to_float(ob.bids[0].price) if ob.bids else None
                results.append(OptionInfo(
                    name=option.name,
                    ticker=option.ticker,
                    strike=strike_price,
                    expiration=exp.strftime("%Y-%m-%d") if exp else None,
                    direction=direction_str,
                    instrument_id=option.uid,
                    best_ask=best_ask,
                    best_bid=best_bid
                ))
            # Dump only filtered options to a file for debugging
            with open(f"{ticker}_filtered_options.json", "w", encoding="utf-8") as f:
                json.dump([r.dict() for r in results], f, ensure_ascii=False, indent=2, default=str)
    except Exception as e:
        return {"error": str(e)}
    return ShareOptionsResponse(options=results)

def print_conversation(response):
    print("\n--- Conversation Trace ---\n")
    for msg in response["messages"]:
        if msg.__class__.__name__ == "HumanMessage":
            print(f"User: {msg.content}")
        elif msg.__class__.__name__ == "AIMessage":
            # If the AIMessage includes tool calls, show them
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
    # The last AIMessage is the final answer
    for msg in reversed(response["messages"]):
        if msg.__class__.__name__ == "AIMessage" and msg.content:
            print(f"AI: {msg.content}")
            break

model = init_chat_model(
    # "openai:gpt-4.1",
    "openai:gpt-4o-mini",
    # "openai:gpt-4.1-mini",
    # "openai:gpt-4.1-nano",
    temperature=0
)

agent = create_react_agent(
    model=model,
    tools=[get_share_options, get_order_book],
    response_format=WeatherResponse  
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "what options are available for GAZP?"}]}
)


print_conversation(response)
