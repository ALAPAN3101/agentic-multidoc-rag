"""
LLM provider factory for OmniAgent Pro.

Responsibilities:
- Instantiate chat models safely
- Validate API keys explicitly
- Provide deterministic, debuggable behavior
"""

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from config import (
    OPENAI_API_KEY,
    GROQ_API_KEY,
    GOOGLE_API_KEY,
)


# =========================================================
# INTERNAL HELPERS
# =========================================================

def _require_key(key: str | None, name: str):
    if not key:
        raise RuntimeError(
            f"{name} is required but not found. "
            f"Please export {name} in your environment."
        )


# =========================================================
# MODEL FACTORY
# =========================================================

def get_llm_instance(choice: str):
    """
    Create and return an LLM instance based on UI selection.

    Supported providers:
    - Groq (Llama 3.1 8B, Mixtral)
    - OpenAI (GPT-4o)
    - Google (Gemini)

    Args:
        choice (str): Model label from Streamlit UI

    Returns:
        Chat model instance
    """

    choice = choice.strip().lower()

    # -------------------------------------------------
    # GROQ MODELS (FAST + TOOL-FRIENDLY)
    # -------------------------------------------------
    if "llama 3.1 8b" in choice:
        _require_key(GROQ_API_KEY, "GROQ_API_KEY")
        return ChatGroq(
            model="llama-3.1-8b-instant",
            api_key=GROQ_API_KEY,
            temperature=0.0,
        )

    if "mixtral" in choice:
        _require_key(GROQ_API_KEY, "GROQ_API_KEY")
        return ChatGroq(
            model="mixtral-8x7b-32768",
            api_key=GROQ_API_KEY,
            temperature=0.0,
        )

    # -------------------------------------------------
    # OPENAI (STRONG REASONING)
    # -------------------------------------------------
    if "gpt-4o" in choice:
        _require_key(OPENAI_API_KEY, "OPENAI_API_KEY")
        return ChatOpenAI(
            model="gpt-4o",
            api_key=OPENAI_API_KEY,
            temperature=0.0,
        )

    # -------------------------------------------------
    # GOOGLE GEMINI (STRICTLY VALIDATED)
    # -------------------------------------------------
    if "gemini" in choice:
        _require_key(GOOGLE_API_KEY, "GOOGLE_API_KEY")

        # ✅ ONLY VERIFIED WORKING MODEL
        return ChatGoogleGenerativeAI(
            model="models/gemini-1.5-flash",
            google_api_key=GOOGLE_API_KEY,
            temperature=0.0,
        )

    # -------------------------------------------------
    # FAIL FAST (NO SILENT FALLBACK)
    # -------------------------------------------------
    raise ValueError(
        f"Unsupported model selection: {choice}"
    )
