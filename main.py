from tinkoff.invest import Client, InstrumentStatus
from tinkoff.invest.schemas import InstrumentIdType
from dotenv import load_dotenv
import os
from datetime import datetime, timedelta, timezone

load_dotenv()
TOKEN = os.getenv('TOKEN')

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
        orderbook = client.market_data.get_order_book(figi=share.figi, depth=1)
        current_price = orderbook.last_price or orderbook.close_price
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
            if exp and now <= exp <= one_month_later:
                # Get order book for the option using instrument_id
                ob = client.market_data.get_order_book(instrument_id=option.uid, depth=1)
                ask_price = ob.asks[0].price if ob.asks else None
                bid_price = ob.bids[0].price if ob.bids else None

                print(f"Option Name: {option.name}")
                print(f"Ticker: {option.ticker}")
                print(f"Strike Price: {option.strike_price}")
                print(f"Expiration Date: {option.expiration_date}")
                print(f"*Ask (Buy) Price: {ask_price}")
                print(f"Bid (Sell) Price: {bid_price}")
                print("-" * 30)

if __name__ == "__main__":
    get_gazp_options()