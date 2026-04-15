import os
import asyncio
import time
from typing import Callable, Any
from functools import wraps

from google.adk.agents import Agent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.genai import types

# CONFIGURATION
APP_NAME = "simple_search_agent"
USER_ID = "user_default"
SESSION_ID = "session_01"

# RATE LIMITING & RETRY CONFIGURATION
MAX_RETRIES = 3
INITIAL_BACKOFF_SECONDS = 2
MAX_BACKOFF_SECONDS = 60


def exponential_backoff_retry(max_retries: int = MAX_RETRIES):
    """Decorator to add exponential backoff retry logic for rate limit errors."""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            backoff = INITIAL_BACKOFF_SECONDS
            last_exception = None
            
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    error_str = str(e)
                    # Check if it's a rate limit error (429 or related)
                    if any(keyword in error_str for keyword in ['429', 'RESOURCE_EXHAUSTED', 'quota', 'rate_limit']):
                        if attempt < max_retries - 1:
                            wait_time = min(backoff + 0.1 * asyncio.get_event_loop().time(), MAX_BACKOFF_SECONDS)
                            print(f"Rate limit hit. Retrying in {wait_time:.1f}s (Attempt {attempt + 1}/{max_retries})...")
                            await asyncio.sleep(wait_time)
                            backoff *= 2
                            last_exception = e
                        else:
                            raise
                    else:
                        # Not a rate limit error, raise immediately
                        raise
            
            if last_exception:
                raise last_exception
        return wrapper
    return decorator

# AGENT DEFINITION
root_agent = Agent(
    name="search_agent",
    model="gemini-2.5-flash",
    description="A helpful assistant that can search Google.",
    instruction="""
    You are a helpful assistant with access to Google Search.
    
    If the user asks a question that requires current information or facts, use the 'google_search' tool.
    Always cite your sources implicitly by providing the answer clearly based on the search results.
    """,
    # This is the only tool enabled
    tools=[google_search]
)

def load_env():
    """Load environment variables from a local .env file."""
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as env_file:
        for line in env_file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


async def setup_session_and_runner():
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY not set or invalid. "
            "Please set your API key in the .env file or environment variables. "
            "Get your key at: https://aistudio.google.com"
        )

    session_service = InMemorySessionService()
    session = await session_service.create_session(app_name=APP_NAME, user_id=USER_ID, session_id=SESSION_ID)
    runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)
    return session, runner

# Agent Interaction
@exponential_backoff_retry(max_retries=MAX_RETRIES)
async def call_agent_async(query: str) -> str:
    """Call the agent with exponential backoff retry on rate limit errors."""
    content = types.Content(role='user', parts=[types.Part(text=query)])
    session, runner = await setup_session_and_runner()
    events = runner.run_async(user_id=USER_ID, session_id=SESSION_ID, new_message=content)

    final_response = None
    async for event in events:
        if event.is_final_response():
            final_response = event.content.parts[0].text
            print("Agent Response: ", final_response)
        await asyncio.sleep(0.5)  # Reduced sleep between events
    
    return final_response

if __name__ == "__main__":
    load_env()
    asyncio.run(call_agent_async("what's the latest ai news?"))