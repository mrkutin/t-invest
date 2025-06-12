from langgraph.prebuilt import create_react_agent
from langchain.chat_models import init_chat_model
from langgraph.checkpoint.memory import InMemorySaver
from datetime import datetime, timezone

from tinkoff_tools import get_share, get_share_options, get_asset_fundamentals, get_candles, get_portfolio, post_order
from vector_tools import store_trade, search_similar_trades

from dotenv import load_dotenv
load_dotenv()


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
    "- Main recommended strategy: name, rationale, option(s) details (ticker, strike, expiry, type, premium, contract size (lot)), number of contracts, total cost (show calculation), breakeven prices, max loss, and why this trade is suitable now."
    "- Two alternative strategies: one more aggressive (higher risk/higher reward), and one more conservative (lower risk/lower reward or longer-term). For each, provide the same details and explain the rationale and trade-offs."
    "Use clear section headers and bullet points for readability. All numbers must be shown with units (e.g., rubles, contracts, days). Do NOT use tables in your output."
    "If the user asks to buy instruments, use the post_order tool to place the order. For limit orders, suggest a minimal price that will ensure instant execution (for example, use the current best ask price or slightly higher)."

    "Ask clarifying questions only if needed (e.g., missing data or ambiguous results). "
    "Your responses must be professional, analytical, and actionable, with clear justifications using real data and calculations."

    "IMPORTANT: Whenever the user selects a recommendation (Main, Alternative 1, or Alternative 2), you MUST call the store_trade tool with the full text of the selected recommendation, the option expiration date, and the share ticker. This ensures the user's chosen strategy is saved in the database for future reference."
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
    # Uncomment to run the agent example:
    response = agent.invoke(
        {"messages": [{"role": "user", "content": "what are the best options for GAZP to buy today?"}]}
    )
    print_conversation(response)