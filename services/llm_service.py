import os
import asyncio
from dotenv import load_dotenv

load_dotenv()

# We will use a mock implementation by default if OPENAI_API_KEY is not set
USE_MOCK = not bool(os.getenv("OPENAI_API_KEY"))

class LLMService:
    @staticmethod
    async def summarize_text(text: str, max_length: int = 150) -> str:
        """
        Summarizes the given text.
        """
        # Simulate network delay for realistic async behavior
        await asyncio.sleep(1)
        
        if USE_MOCK:
            return f"[MOCK SUMMARY]: {text[:max_length]}... (simulated summarization)"
            
        # In a real scenario, we'd use the OpenAI SDK here
        # import openai
        # response = openai.chat.completions.create(...)
        return "This feature requires an active OpenAI API key."

    @staticmethod
    async def answer_question(context: str, question: str) -> str:
        """
        Answers a question based on the provided context.
        """
        await asyncio.sleep(1)
        
        if USE_MOCK:
            return f"[MOCK ANSWER]: To answer '{question}', the context mentions: '{context[:50]}...'"
            
        return "This feature requires an active OpenAI API key."
