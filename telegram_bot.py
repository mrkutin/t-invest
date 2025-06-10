import os
import asyncio
import re

from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import Message
from aiogram.fsm.storage.memory import MemoryStorage
from logging import getLogger
from agent import agent, print_conversation
from aiogram.utils.formatting import Bold, Text

from dotenv import load_dotenv
load_dotenv()
TELEGRAM_API_TOKEN = os.getenv("TELEGRAM_API_TOKEN")
TELEGRAM_ALLOWED_USER_ID = int(os.getenv("TELEGRAM_ALLOWED_USER_ID"))

class TInvestTelegramBot:
    MAX_LEN = 4096

    @staticmethod
    def smart_chunk(text, max_len=4096):
        paragraphs = text.split('\n\n')
        chunks = []
        current = ''
        for para in paragraphs:
            # +2 for the double newline that was removed
            if len(current) + len(para) + 2 <= max_len:
                if current:
                    current += '\n\n' + para
                else:
                    current = para
            else:
                if current:
                    chunks.append(current)
                if len(para) <= max_len:
                    current = para
                else:
                    # If a single paragraph is too long, split by single newlines
                    lines = para.split('\n')
                    sub_current = ''
                    for line in lines:
                        if len(sub_current) + len(line) + 1 <= max_len:
                            if sub_current:
                                sub_current += '\n' + line
                            else:
                                sub_current = line
                        else:
                            if sub_current:
                                chunks.append(sub_current)
                            if len(line) <= max_len:
                                sub_current = line
                            else:
                                # If a single line is too long, hard split
                                for i in range(0, len(line), max_len):
                                    chunks.append(line[i:i+max_len])
                                sub_current = ''
                    if sub_current:
                        chunks.append(sub_current)
                    current = ''
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def markdown_to_telegram(text):
        # Replace headers (## or ###) with bold and a blank line after
        text = re.sub(r'^(##+ )(.+)$', r'*\2*\n', text, flags=re.MULTILINE)
        # Replace **bold** with *bold*
        text = re.sub(r'\*\*(.+?)\*\*', r'*\1*', text)
        # Remove other markdown: backticks, underscores, etc.
        text = re.sub(r'[`_]', '', text)
        # Optionally, collapse multiple blank lines
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def __init__(self):
        self.bot = Bot(token=TELEGRAM_API_TOKEN)
        self.storage = MemoryStorage()
        self.dp = Dispatcher(storage=self.storage)
        
        self._register_handlers()
        print("T-Invest Telegram bot initialized")
        
    def _register_handlers(self):
        """Register message handlers"""
        self.dp.message.register(self.start_command, Command(commands=["start", "help"]))
        self.dp.message.register(self.new_command, Command(commands=["new"]))
        self.dp.message.register(self.process_message)
        
    async def start_command(self, message: Message):
        """Handle /start and /help commands"""
        if message.from_user.id != TELEGRAM_ALLOWED_USER_ID:
            await message.answer("Sorry, you are not authorized to use this bot.")
            return
        welcome_text = (
            "👋 Hello! I'm your T-Invest assistant.\n\n"
            "Ask me about stocks, options, or spot prices (e.g.:\n"
            "- What options are available for GAZP?\n"
            "- What spot prices for SBER?)"
        )
        await message.answer(welcome_text)
        
    async def new_command(self, message: Message):
        """Handle /new command to start a new conversation/thread"""
        if message.from_user.id != TELEGRAM_ALLOWED_USER_ID:
            await message.answer("Sorry, you are not authorized to use this bot.")
            return
        # Clean up the agent's memory for this thread
        agent.checkpointer.delete_thread(thread_id=str(message.chat.id))
        await message.answer("Started a new conversation. Your next message will use a new context.")
    
    async def process_message(self, message: types.Message):
        """Process user messages and provide investment analysis"""
        user_query = message.text
        user_id = message.from_user.id
        chat_id = message.chat.id
        
        if user_id != TELEGRAM_ALLOWED_USER_ID:
            await message.answer("Sorry, you are not authorized to use this bot.")
            return
        print(f"Received query from user {user_id}: {user_query}")
        
        # Send typing status
        await self.bot.send_chat_action(chat_id=chat_id, action="typing")
        
        try:
            # First, let user know we're working on it
            await message.answer("Processing your query, please wait...")
            
            # Pass the user's query to the agent
            config = {"configurable": {"thread_id": str(message.chat.id)}}
            response = agent.invoke({"messages": [{"role": "user", "content": user_query}]}, config=config)
            
            # Optionally print the conversation for debugging
            print_conversation(response)
            
            # Get the agent's final answer
            final_answer = None
            for msg in reversed(response["messages"]):
                if msg.__class__.__name__ == "AIMessage" and msg.content:
                    final_answer = msg.content
                    break

            if final_answer:
                # Split output into paragraphs starting with '##' only
                paragraphs = re.split(r'(?=^## )', final_answer, flags=re.MULTILINE)
                for para in paragraphs:
                    para = para.strip()
                    if not para:
                        continue
                    tg_text = self.markdown_to_telegram(para)
                    if len(tg_text) > self.MAX_LEN:
                        chunks = self.smart_chunk(tg_text, self.MAX_LEN)
                        for chunk in chunks:
                            await message.answer(chunk, parse_mode='Markdown')
                    else:
                        await message.answer(tg_text, parse_mode='Markdown')
            else:
                await message.answer("Sorry, I couldn't find an answer to your question.")

        except Exception as e:
            print(f"Error processing message: {e}")
            await message.answer("I encountered an error while processing your request. Please try again later.")
    
    async def start_polling(self):
        """Start the bot"""
        print("Starting the T-Invest Telegram bot")
        await self.dp.start_polling(self.bot)

if __name__ == "__main__":
    bot = TInvestTelegramBot()
    asyncio.run(bot.start_polling())