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
    ask_price: Optional[float]
    ask_qty: Optional[int]

class ShareOptionsResponse(BaseModel):
    options: List[OptionInfo]

# --- NEW TOOL ---
def get_share_options(ticker: str):
    """Get all available options for a given share ticker (e.g., 'GAZP'), only for the earliest expiration date."""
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
            options = client.instruments.options_by(
                basic_asset_uid=gazp_uid,
                basic_asset_position_uid=gazp_position_uid
            )
            # Find the smallest (earliest) expiration date
            min_exp = None
            for option in options.instruments:
                exp = option.expiration_date
                if isinstance(exp, str):
                    try:
                        exp = datetime.fromisoformat(exp)
                        if exp.tzinfo is None:
                            exp = exp.replace(tzinfo=timezone.utc)
                    except Exception:
                        continue
                if exp and (min_exp is None or exp < min_exp):
                    min_exp = exp
            # Collect only options with the earliest expiration date
            for option in options.instruments:
                exp = option.expiration_date
                if isinstance(exp, str):
                    try:
                        exp = datetime.fromisoformat(exp)
                        if exp.tzinfo is None:
                            exp = exp.replace(tzinfo=timezone.utc)
                    except Exception:
                        continue
                if exp != min_exp:
                    continue
                strike_price = quotation_to_float(option.strike_price)
                direction_str = "CALL" if option.direction == OptionDirection.OPTION_DIRECTION_CALL else (
                    "PUT" if option.direction == OptionDirection.OPTION_DIRECTION_PUT else str(option.direction)
                )
                ob = client.market_data.get_order_book(instrument_id=option.uid, depth=1)
                ask_price = quotation_to_float(ob.asks[0].price) if ob.asks else None
                ask_quantity = ob.asks[0].quantity if ob.asks else None
                results.append({
                    "name": option.name,
                    "ticker": option.ticker,
                    "strike": strike_price,
                    "expiration": exp.strftime("%Y-%m-%d") if exp else None,
                    "direction": direction_str,
                    "ask_price": ask_price,
                    "ask_qty": ask_quantity
                })
    except Exception as e:
        return {"error": str(e)}
    return results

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
    tools=[get_share_options],
    response_format=WeatherResponse  
)

response = agent.invoke(
    {"messages": [{"role": "user", "content": "what options are available for GAZP?"}]}
)


print_conversation(response)
