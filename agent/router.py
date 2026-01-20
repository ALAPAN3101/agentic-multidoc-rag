"""
Deterministic router for OmniAgent Pro.

Decides which capability should handle the user's query:
- CHAT      → General LLM reasoning
- PDF       → PDF RAG (only if a document is uploaded)
- WEB       → External / real-time web search
- RESEARCH  → Academic / paper-style queries
"""

from typing import Literal

Route = Literal["CHAT", "PDF", "WEB", "RESEARCH"]


def route_query(query: str, has_pdf: bool) -> Route:
    """
    Deterministically classify the user's query.
    """
    q = query.lower().strip()

    # -------------------------
    # PDF RAG (highest priority)
    # -------------------------
    if has_pdf and any(
        k in q for k in [
            "document",
            "pdf",
            "this file",
            "uploaded",
            "resume",
            "cv",
            "section",
            "according to",
            "summary of",
            "what is this document",
        ]
    ):
        return "PDF"

    # -------------------------
    # WEB SEARCH
    # -------------------------
    if any(
        k in q for k in [
            "latest",
            "current",
            "today",
            "news",
            "recent",
            "live",
            "update",
        ]
    ):
        return "WEB"

    # -------------------------
    # RESEARCH / ACADEMIC
    # -------------------------
    if any(
        k in q for k in [
            "research paper",
            "arxiv",
            "journal",
            "theory",
            "proof",
            "derive",
            "algorithm",
        ]
    ):
        return "RESEARCH"

    # -------------------------
    # DEFAULT
    # -------------------------
    return "CHAT"
