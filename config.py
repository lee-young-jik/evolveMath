"""
Configuration module for API keys and settings.
Loads from environment variables with fallback to .env file.
Uses OpenRouter API exclusively (NOT OpenAI API directly).
"""
import os
from dotenv import load_dotenv

# Load .env file if it exists
load_dotenv()

# API Keys (OpenRouter only)
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")

# OpenRouter API Base URL (NOT OpenAI)
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"


# Model configurations - google/gemini-3-flash-preview
MODELS = {
    "mutator": "google/gemini-3-flash-preview",
    "crossover": "google/gemini-3-flash-preview",
    "validator": "google/gemini-3-flash-preview",
    "advisor": "google/gemini-3-flash-preview",
    "code_generator": "google/gemini-3-flash-preview",
    "selector": "google/gemini-3-flash-preview",
    "modifier": "google/gemini-3-flash-preview",
}

# Optional late-stage models (e.g., GPT-4/5 class) when USE_LATE_MODELS=1
LATE_MODELS = {
    "mutator": "openai/gpt-5.2",
    "crossover": "openai/gpt-5.2",
}


# Default parameters


DEFAULT_PARAMS = {
    "easy_ratio": 0.8,  # 80% chance of easy mutation/crossover
    "population_size": 5,  # Number of problems per generation
    "mutation_only": False,  # When true, mutate all seeds and skip crossover
}



def get_llm_config(agent_name: str) -> dict:
    """Get LLM configuration for a specific agent using OpenRouter API."""
    use_late = os.getenv("USE_LATE_MODELS", "0") == "1"
    model = MODELS.get(agent_name, "google/gemini-3-pro-preview")
    if use_late:
        model = LATE_MODELS.get(agent_name, model)
    return {
        "model": model,
        "api_key": OPENROUTER_API_KEY,
        "base_url": OPENROUTER_API_BASE,
        "timeout": 300,  # 여유 있게 5분
        "max_retries": 5,
        "max_tokens": 20000,  # 넉넉한 출력 토큰
    }


def validate_config():
    """Validate that required configuration is present."""
    errors = []
    
    if not OPENROUTER_API_KEY:
        errors.append("OPENROUTER_API_KEY is not set")
    
    if not TAVILY_API_KEY:
        errors.append("TAVILY_API_KEY is not set (web search will not work)")
    
    return errors
