"""
Web search tools for OmniAgent Pro.

Provides:
- DuckDuckGo web search
- Wikipedia lookup
- Arxiv search
"""

from langchain_community.tools import (
    DuckDuckGoSearchRun,
    WikipediaQueryRun,
    ArxivQueryRun,
)

from langchain_community.utilities import (
    WikipediaAPIWrapper,
    ArxivAPIWrapper,
)


def get_web_tools():
    """
    Return web-based research tools with proper attribution.
    """

    return [
        DuckDuckGoSearchRun(
            name="web_search",
        ),
        WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(),
        ),
        ArxivQueryRun(
            api_wrapper=ArxivAPIWrapper(),
        ),
    ]
