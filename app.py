import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import ArxivQueryRun, DuckDuckGoSearchRun, WikipediaQueryRun
from langchain.agents import initialize_agent, AgentType
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Search Agent",
    page_icon="🔍",
    layout="wide",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ---- global background ---- */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #f0f0f0;
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.05);
    border-right: 1px solid rgba(255,255,255,0.1);
}

/* ---- header ---- */
.main-header {
    text-align: center;
    padding: 1.5rem 0 0.5rem;
}
.main-header h1 {
    font-size: 2.4rem;
    font-weight: 800;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}
.main-header p {
    color: rgba(255,255,255,0.55);
    font-size: 0.95rem;
}

/* ---- tool badge pills ---- */
.tool-badges {
    display: flex;
    gap: 0.5rem;
    justify-content: center;
    flex-wrap: wrap;
    margin-bottom: 1.2rem;
}
.badge {
    padding: 4px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.03em;
}
.badge-wiki  { background: rgba(99,102,241,0.25); color: #a5b4fc; border: 1px solid #6366f1; }
.badge-arxiv { background: rgba(16,185,129,0.20); color: #6ee7b7; border: 1px solid #10b981; }
.badge-duck  { background: rgba(245,158,11,0.20); color: #fcd34d; border: 1px solid #f59e0b; }

/* ---- chat messages ---- */
[data-testid="stChatMessage"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 12px !important;
    margin-bottom: 0.6rem;
}

/* ---- chat input ---- */
[data-testid="stChatInput"] textarea {
    background: rgba(255,255,255,0.07) !important;
    color: #f0f0f0 !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 10px !important;
}

/* ---- sidebar labels ---- */
.sidebar-label {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.5);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.3rem;
}

/* ---- clear button ---- */
div[data-testid="stButton"] button {
    width: 100%;
    background: rgba(239,68,68,0.15);
    color: #fca5a5;
    border: 1px solid rgba(239,68,68,0.4);
    border-radius: 8px;
    font-weight: 600;
}
div[data-testid="stButton"] button:hover {
    background: rgba(239,68,68,0.30);
}
</style>
""", unsafe_allow_html=True)

# ── Tools (cached so they don't reinitialise on every rerun) ──────────────────
@st.cache_resource
def load_tools():
    api_wrapper_wiki = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)
    wiki = WikipediaQueryRun(api_wrapper=api_wrapper_wiki)

    api_wrapper_arxiv = ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=300)
    arxiv = ArxivQueryRun(api_wrapper=api_wrapper_arxiv)

    search = DuckDuckGoSearchRun(name="Search")
    return [wiki, arxiv, search]

tools = load_tools()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown('<p class="sidebar-label">Groq API Key</p>', unsafe_allow_html=True)
    api_key = st.text_input("", placeholder="gsk_...", type="password", label_visibility="collapsed")

    st.markdown('<p class="sidebar-label">Model</p>', unsafe_allow_html=True)
    model_choice = st.selectbox(
        "",
        ["llama3-70b-8192", "llama3-8b-8192", "mixtral-8x7b-32768", "gemma2-9b-it"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("### 🛠️ Active Tools")
    st.markdown("""
    - 🔵 **Wikipedia** — encyclopaedic facts  
    - 🟢 **ArXiv** — research papers  
    - 🟡 **DuckDuckGo** — live web search  
    """)

    st.markdown("---")
    if st.button("🗑️ Clear Conversation"):
        st.session_state["messages"] = []
        st.rerun()

    st.markdown("---")
    st.markdown('<p style="color:rgba(255,255,255,0.3);font-size:0.75rem;text-align:center;">Powered by Groq + LangChain</p>', unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🔍 AI Search Agent</h1>
    <p>Ask anything — I'll search Wikipedia, ArXiv & the web in real time.</p>
</div>
<div class="tool-badges">
    <span class="badge badge-wiki">🔵 Wikipedia</span>
    <span class="badge badge-arxiv">🟢 ArXiv</span>
    <span class="badge badge-duck">🟡 DuckDuckGo</span>
</div>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a helpful research assistant. "
    "Use Wikipedia for factual/encyclopaedic questions, ArXiv for academic/research questions, "
    "and DuckDuckGo for recent news or anything else. "
    "Always cite which source you used."
)

if "messages" not in st.session_state:
    st.session_state["messages"] = []

# ── Render conversation history ───────────────────────────────────────────────
for msg in st.session_state["messages"]:
    avatar = "🧑" if msg["role"] == "user" else "🤖"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["content"])

# ── Chat input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask me anything… e.g. 'What is quantum entanglement?'"):

    if not api_key:
        st.warning("⚠️ Please enter your **Groq API Key** in the sidebar to continue.", icon="🔑")
        st.stop()

    # Save & display user message
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    # Build LLM + agent
    llm = ChatGroq(api_key=api_key, model=model_choice, streaming=True)

    search_agent = initialize_agent(
        tools=tools,
        llm=llm,
        agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
        verbose=True,
        handle_parsing_errors=True,
    )

    # Run agent with live thought display
    with st.chat_message("assistant", avatar="🤖"):
        st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=True)
        try:
            # Build a concise history string for context
            history_text = "\n".join(
                f"{m['role'].capitalize()}: {m['content']}"
                for m in st.session_state["messages"][:-1]  # exclude current prompt
            )
            full_input = (
                f"System: {SYSTEM_PROMPT}\n\n"
                f"{history_text}\n\n"
                f"User: {prompt}"
            ).strip()

            response = search_agent.run(full_input, callbacks=[st_cb])
        except Exception as e:
            response = f"❌ Something went wrong: {e}"

        st.markdown(response)
        st.session_state["messages"].append({"role": "assistant", "content": response})