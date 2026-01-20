"""
Global configuration for OmniAgent Pro.

- Handles API key loading from environment variables
- Defines default LLM behavior and tuning parameters
"""

import os

# ==================================================
# SAFE SECRET LOADING
# ==================================================

def get_required_secret(env_name: str) -> str:
    value = os.getenv(env_name)
    if not value:
        raise RuntimeError(
            f"Missing environment variable: {env_name}. "
            f"Please export it in your terminal."
        )
    return value


def get_optional_secret(env_name: str) -> str | None:
    return os.getenv(env_name)


# ==================================================
# API KEYS (ALL OPTIONAL AT LOAD TIME)
# ==================================================

OPENAI_API_KEY = get_optional_secret("OPENAI_API_KEY")
GROQ_API_KEY = get_optional_secret("GROQ_API_KEY")
GOOGLE_API_KEY = get_optional_secret("GOOGLE_API_KEY")


# ==================================================
# LLM DEFAULT CONFIGURATION
# ==================================================

DEFAULT_MODEL_PROVIDER = "openai"  # openai | groq | gemini
DEFAULT_MODEL_NAME = "gpt-4o"

TEMPERATURE = 0.0
MAX_TOKENS = 1024
STREAMING = False   # Streaming handled by LangGraph, not model
