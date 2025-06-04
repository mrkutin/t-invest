from tinkoff.invest import Client, InstrumentStatus, OptionDirection
from tinkoff.invest.schemas import InstrumentIdType
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta, timezone

load_dotenv()
TOKEN = os.getenv('TOKEN')

def quotation_to_float(q):
    if q is None:
        return None
    return round(q.units + q.nano / 1e9, 2)

def get_gazp_options():
    with Client(TOKEN) as client:
        share = client.instruments.share_by(
            id="GAZP",
            id_type=InstrumentIdType.INSTRUMENT_ID_TYPE_TICKER,
            class_code="TQBR"
        ).instrument
        gazp_uid = share.asset_uid
        gazp_position_uid = share.position_uid
        # Get current price for GAZP
        orderbook = client.market_data.get_order_book(instrument_id=share.uid, depth=1)
        current_price = quotation_to_float(orderbook.last_price) or quotation_to_float(orderbook.close_price)
        print(f"Current GAZP price: {current_price}")
        # Use both UIDs in the options_by call
        options = client.instruments.options_by(
            basic_asset_uid=gazp_uid,
            basic_asset_position_uid=gazp_position_uid
        )
        now = datetime.now(timezone.utc)
        one_month_later = now + timedelta(days=30)
        for option in options.instruments:
            # Ensure expiration_date is a datetime object and timezone-aware
            exp = option.expiration_date
            if isinstance(exp, str):
                try:
                    exp = datetime.fromisoformat(exp)
                    if exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                except Exception:
                    continue
            # if exp and now <= exp <= one_month_later:
            strike_price = quotation_to_float(option.strike_price)
            if (
                strike_price == 130.00
                and option.buy_available_flag == True
                and exp.strftime("%Y-%m-%d") == "2025-06-25"
                and option.direction == OptionDirection.OPTION_DIRECTION_CALL
            ):
                # Get order book for the option using instrument_id
                ob = client.market_data.get_order_book(instrument_id=option.uid, depth=10)
                ask_price = quotation_to_float(ob.asks[0].price) if ob.asks else None
                ask_quantity = ob.asks[0].quantity if ob.asks else None

                direction_str = "CALL" if option.direction == OptionDirection.OPTION_DIRECTION_CALL else (
                    "PUT" if option.direction == OptionDirection.OPTION_DIRECTION_PUT else str(option.direction)
                )

                print(f"Option Name: {option.name}")
                print(f"Ticker: {option.ticker}")
                print(f"Strike Price: {strike_price}")
                print(f"Expiration Date: {option.expiration_date}")
                print(f"Ask (Buy) Price: {ask_price}")
                print(f"Ask Available Qty: {ask_quantity}")
                print(f"Direction: {direction_str}")
                print("-" * 30)

if __name__ == "__main__":
    get_gazp_options()