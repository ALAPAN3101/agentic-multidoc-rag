"""
LangGraph-based agent builder for OmniAgent Pro.

Features:
- Deterministic routing (no LLM routing)
- Strict tool enforcement
- Multi-document PDF RAG
- Clean tool attribution
"""

from typing import TypedDict, Annotated, List, Literal

from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph.message import add_messages

from langchain_core.messages import BaseMessage

from agent.router import route_query
from llm.models import get_llm_instance
from tools.web import get_web_tools
from tools.pdf_rag import build_pdf_tool


# =========================================================
# STATE
# =========================================================

Route = Literal["CHAT", "WEB", "PDF"]


class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]
    route: Route
    tool_used: str | None


# =========================================================
# AGENT BUILDER
# =========================================================

def build_agent(model_choice: str, uploaded_files=None):

    has_pdf = bool(uploaded_files)

    # -----------------------------
    # LLM
    # -----------------------------
    llm = get_llm_instance(model_choice)

    # -----------------------------
    # TOOLS (STRICT)
    # -----------------------------
    web_tools = get_web_tools()

    pdf_tool = build_pdf_tool(uploaded_files) if uploaded_files else None

    # -----------------------------
    # ROUTER NODE (NO LLM)
    # -----------------------------
    def router_node(state: AgentState):
        query = state["messages"][-1].content
        route = route_query(query, has_pdf)

        return {
            "route": route,
        }

    # -----------------------------
    # CHAT NODE (NO TOOLS)
    # -----------------------------
    def chat_node(state: AgentState):
        response = llm.invoke(state["messages"])
        return {
            "messages": [response],
            "tool_used": "CHAT",
        }

    # -----------------------------
    # WEB NODE (DETERMINISTIC TOOL)
    # -----------------------------
    web_llm = llm.bind_tools(web_tools)
    web_tool_node = ToolNode(web_tools, handle_tool_errors=True)

    def web_agent_node(state: AgentState):
        response = web_llm.invoke(state["messages"])
        return {
            "messages": [response],
            "tool_used": "WEB",
        }

    # -----------------------------
    # PDF NODE (RAG IS MANDATORY)
    # -----------------------------
    pdf_llm = llm.bind_tools([pdf_tool]) if pdf_tool else llm
    pdf_tool_node = ToolNode([pdf_tool], handle_tool_errors=True) if pdf_tool else None

    def pdf_agent_node(state: AgentState):
        response = pdf_llm.invoke(state["messages"])
        return {
            "messages": [response],
            "tool_used": "PDF",
        }

    # -----------------------------
    # GRAPH
    # -----------------------------
    graph = StateGraph(AgentState)

    graph.add_node("router", router_node)
    graph.add_node("chat", chat_node)

    graph.add_node("web_agent", web_agent_node)
    graph.add_node("web_tool", web_tool_node)

    graph.add_node("pdf_agent", pdf_agent_node)
    if pdf_tool_node:
        graph.add_node("pdf_tool", pdf_tool_node)

    # Entry
    graph.add_edge(START, "router")

    # Routing
    graph.add_conditional_edges(
        "router",
        lambda s: s["route"],
        {
            "CHAT": "chat",
            "WEB": "web_agent",
            "PDF": "pdf_agent",
        },
    )

    # Web tool loop
    graph.add_edge("web_agent", "web_tool")
    graph.add_edge("web_tool", END)

    # PDF tool loop
    if pdf_tool_node:
        graph.add_edge("pdf_agent", "pdf_tool")
        graph.add_edge("pdf_tool", END)
    else:
        graph.add_edge("pdf_agent", END)

    # Chat ends immediately
    graph.add_edge("chat", END)

    return graph.compile(
        checkpointer=MemorySaver()
    )
