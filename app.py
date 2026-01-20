import streamlit as st
import uuid
from typing import List

from langchain_core.messages import HumanMessage
from agent.graph import build_agent


# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="OmniAgent Pro",
    layout="wide",
)

st.title("🤖 Alapan's Personal Agent")
st.caption("Well-routed, Source-Aware Agentic AI")


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.header("⚙️ Settings")

    model_option = st.selectbox(
        "Choose Model",
        [
            "Llama 3.1 8B (via Groq)",
            "Mixtral 8x7B (via Groq)",
            "Gemini 1.5 Pro (Google)",
            "GPT-4o (OpenAI)",
        ],
    )

    uploaded_files = st.file_uploader(
        "Upload PDFs (optional, multiple allowed)",
        type="pdf",
        accept_multiple_files=True,
    )

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()


# =========================================================
# SESSION STATE
# =========================================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())


# =========================================================
# NORMALIZE FILE METADATA FOR CACHING
# =========================================================
def _file_signature(files: List) -> tuple:
    """
    Create a stable cache key for uploaded files.
    """
    if not files:
        return ()

    return tuple(
        (f.name, f.size)
        for f in files
    )


file_signature = _file_signature(uploaded_files)


# =========================================================
# BUILD + CACHE AGENT (SAFE)
# =========================================================
@st.cache_resource(show_spinner=False)
def get_agent(model_option: str, file_sig: tuple):
    """
    Build agent with a stable cache key.
    """
    return build_agent(model_option, uploaded_files)


agent = get_agent(model_option, file_signature)


# =========================================================
# RENDER CHAT HISTORY
# =========================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant" and msg.get("tool_used"):
            st.caption(f"🛠 Handled by: **{msg['tool_used']}**")


# =========================================================
# CHAT INPUT
# =========================================================
if prompt := st.chat_input("Ask your question..."):

    # 1️⃣ SAVE + RENDER USER MESSAGE
    user_msg = {"role": "user", "content": prompt}
    st.session_state.messages.append(user_msg)

    with st.chat_message("user"):
        st.markdown(prompt)

    # 2️⃣ ASSISTANT RESPONSE
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            events = agent.stream(
                {"messages": [HumanMessage(content=prompt)]},
                config={
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                },
                stream_mode="values",
            )

            final_answer = None
            tool_used = "CHAT"

            for event in events:
                if "messages" in event:
                    final_answer = event["messages"][-1].content

                if event.get("tool_used"):
                    tool_used = event["tool_used"]

            if not final_answer:
                final_answer = "I couldn't generate a reliable answer."

            st.markdown(final_answer)
            st.caption(f"🛠 Handled by: **{tool_used}**")

    # 3️⃣ SAVE ASSISTANT MESSAGE
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": final_answer,
            "tool_used": tool_used,
        }
    )
