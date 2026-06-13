import streamlit as st
import requests
import os
from dotenv import load_dotenv

# Load env variables for initial defaults
load_dotenv()

# API Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="AskFirst AI",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for a modern premium feel
st.markdown("""
<style>
    /* Theme overrides & custom elements */
    .stApp {
        background-color: #0f111a;
        color: #e6e6fa;
    }
    .stSidebar {
        background-color: #161925 !important;
    }
    div.stButton > button:first-child {
        background-color: #6366f1;
        color: white;
        border-radius: 8px;
        border: none;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #4f46e5;
        border: none;
        transform: translateY(-1px);
    }
    .memory-card {
        background-color: #1e2235;
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 8px;
        border-left: 3px solid #6366f1;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .memory-text {
        font-size: 14px;
        color: #cbd5e1;
    }
    .header-gradient {
        background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
</style>
""", unsafe_allow_html=True)

# Initialize Session State
if "active_thread_id" not in st.session_state:
    st.session_state.active_thread_id = None
if "provider" not in st.session_state:
    st.session_state.provider = os.getenv("LLM_PROVIDER", "gemini")
if "gemini_key" not in st.session_state:
    st.session_state.gemini_key = os.getenv("GEMINI_API_KEY", "")
if "openai_key" not in st.session_state:
    st.session_state.openai_key = os.getenv("OPENAI_API_KEY", "")
if "groq_key" not in st.session_state:
    st.session_state.groq_key = os.getenv("GROQ_API_KEY", "")

# Headers helper for custom API settings
def get_api_headers():
    headers = {
        "X-LLM-Provider": st.session_state.provider,
    }
    if st.session_state.gemini_key:
        headers["X-Gemini-API-Key"] = st.session_state.gemini_key
    if st.session_state.openai_key:
        headers["X-OpenAI-API-Key"] = st.session_state.openai_key
    if st.session_state.groq_key:
        headers["X-Groq-API-Key"] = st.session_state.groq_key
    return headers

# Fetching API data
def fetch_threads():
    try:
        response = requests.get(f"{API_URL}/threads")
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Could not connect to backend: {e}")
    return []

def fetch_thread_details(thread_id):
    try:
        response = requests.get(f"{API_URL}/threads/{thread_id}")
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error fetching thread: {e}")
    return None

def fetch_memories():
    try:
        response = requests.get(f"{API_URL}/memories")
        if response.status_code == 200:
            return response.json()
    except Exception as e:
        st.error(f"Error fetching memories: {e}")
    return []

# Sidebar Content
with st.sidebar:
    st.markdown("<h2 class='header-gradient'>AskFirst</h2>", unsafe_allow_html=True)
    st.markdown("---")
    
    # LLM Settings Expander
    with st.expander("LLM Configuration", expanded=False):
        st.session_state.provider = st.selectbox(
            "Provider", 
            ["gemini", "openai", "groq"], 
            index=["gemini", "openai", "groq"].index(st.session_state.provider)
        )
        st.session_state.gemini_key = st.text_input(
            "Gemini API Key", 
            value=st.session_state.gemini_key, 
            type="password"
        )
        st.session_state.openai_key = st.text_input(
            "OpenAI API Key", 
            value=st.session_state.openai_key, 
            type="password"
        )
        st.session_state.groq_key = st.text_input(
            "Groq API Key", 
            value=st.session_state.groq_key, 
            type="password"
        )
        st.info("API keys entered here will override the backend .env file configuration.")

    st.markdown("### Chat Threads")
    
    # New Thread Creation
    if st.button("Start New Chat", use_container_width=True):
        try:
            res = requests.post(f"{API_URL}/threads", json={"title": "New Chat"})
            if res.status_code == 200:
                new_thread = res.json()
                st.session_state.active_thread_id = new_thread["id"]
                st.rerun()
        except Exception as e:
            st.error(f"Error starting thread: {e}")

    # List Threads
    threads = fetch_threads()
    
    # Automatically select first thread if none active
    if not st.session_state.active_thread_id and threads:
        st.session_state.active_thread_id = threads[0]["id"]
        
    for thread in threads:
        col1, col2 = st.columns([5, 1])
        # Thread select button
        is_active = thread["id"] == st.session_state.active_thread_id
        btn_style = "> " if is_active else "  "
        if col1.button(f"{btn_style}{thread['title']}", key=f"t_{thread['id']}", use_container_width=True):
            st.session_state.active_thread_id = thread["id"]
            st.rerun()
        # Delete button
        if col2.button("Delete", key=f"del_{thread['id']}"):
            try:
                requests.delete(f"{API_URL}/threads/{thread['id']}")
                if st.session_state.active_thread_id == thread["id"]:
                    st.session_state.active_thread_id = None
                st.rerun()
            except Exception as e:
                st.error(f"Error deleting thread: {e}")

    st.markdown("---")
    st.markdown("### Current Memories")
    
    # List Memories
    memories = fetch_memories()
    if not memories:
        st.caption("AI doesn't remember anything about you yet. Chat in a thread to establish memory!")
    else:
        for m in memories:
            col_text, col_del = st.columns([5, 1])
            col_text.markdown(f"• {m['content']}")
            if col_del.button("Delete", key=f"m_del_{m['id']}", help="Delete memory"):
                try:
                    requests.delete(f"{API_URL}/memories/{m['id']}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error deleting memory: {e}")
        
        if st.button("Clear All Memories", use_container_width=True):
            try:
                requests.delete(f"{API_URL}/memories")
                st.rerun()
            except Exception as e:
                st.error(f"Error clearing memories: {e}")

# Main Chat Window
st.markdown("<h1 style='text-align: center; margin-bottom: 2rem;'><span class='header-gradient'>AskFirst AI Assistant</span></h1>", unsafe_allow_html=True)

if not st.session_state.active_thread_id:
    st.warning("Please create a chat thread from the sidebar to begin!")
else:
    # Fetch current thread details
    thread_details = fetch_thread_details(st.session_state.active_thread_id)
    
    if thread_details:
        # Title of the chat thread
        st.subheader(f"Conversation: {thread_details['title']}")
        
        # Display Message History
        for msg in thread_details.get("messages", []):
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        
        # User Input Box
        user_input = st.chat_input("Type your message here...")
        
        if user_input:
            # Display user's new message immediately
            with st.chat_message("user"):
                st.write(user_input)
                
            # Call API to post message and generate response
            with st.chat_message("assistant"):
                with st.spinner("AI is thinking..."):
                    try:
                        headers = get_api_headers()
                        payload = {"content": user_input}
                        res = requests.post(
                            f"{API_URL}/threads/{st.session_state.active_thread_id}/messages",
                            json=payload,
                            headers=headers
                        )
                        
                        if res.status_code == 200:
                            response_data = res.json()
                            st.write(response_data["content"])
                            # Auto-rerun after a small delay to update Sidebar titles/memories
                            st.rerun()
                        else:
                            error_detail = res.json().get("detail", "Unknown error")
                            st.error(f"Error: {error_detail}")
                            if "API key" in error_detail:
                                st.warning("Please check your LLM configuration and keys in the sidebar.")
                    except Exception as e:
                        st.error(f"Error sending message: {e}")
    else:
        st.error("Could not load thread details.")
