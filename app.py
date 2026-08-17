from rag_chain import build_chain
from dotenv import load_dotenv
import streamlit as st
import os
os.environ["TRANSFORMERS_VERBOSITY"] = "error"


load_dotenv()

SAMPLE_QUESTIONS = [
    "What should the agent investigate first when a service starts returning HTTP 500 errors?",
    "What are the common causes of database connection pool exhaustion, and how should it be resolved?",
    "When should a recent deployment be considered the likely cause of an incident, and when should the agent recommend a rollback?",
    "What should the agent do if there is no similar historical failure in the past-failures database?",
    "Payment API is returning 500 errors and database connection utilization is at 94%. Have we experienced a similar incident before, and what was the resolution?",
]

st.set_page_config(
    page_title="Production Support Chat",
    page_icon="📡",
    layout="centered",
)


@st.cache_resource
def get_chain():
    return build_chain()


if "messages" not in st.session_state:
    st.session_state.messages = []
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📡 Production Support Agent")
    st.caption("Powered by RAG · Qwen3.6-27B on Groq")
    st.divider()

    st.markdown("**Sample questions**")
    st.caption("Click one to send it instantly.")
    for q in SAMPLE_QUESTIONS:
        if st.button(q, use_container_width=True):
            st.session_state.pending_question = q

    st.divider()
    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages = []

# ── Main ─────────────────────────────────────────────────────────────────────
st.title("Production Support Assistant")
# st.caption(
#    "Ask me anything about your mobile service — connectivity, billing, SIM, roaming, and more.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Resolve question from chat input or sidebar button click
question = st.chat_input("Describe your issue…")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        chain = get_chain()
        response = st.write_stream(chain.stream(question))

    st.session_state.messages.append(
        {"role": "assistant", "content": response})
