"""Full-screen DataScienceGPT UI for Streamlit locally and Community Cloud."""
from pathlib import Path
import os
import streamlit as st
from streamlit.components.v1 import declare_component
from assistant import get_config
from workspace import Workspace

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="DataScienceGPT — Learning workspace", page_icon="📚",
                   layout="wide", initial_sidebar_state="collapsed")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"],.block-container{max-width:100%!important;padding:0!important;}
[data-testid="stHeader"]{height:0!important;background:transparent!important;}
[data-testid="stVerticalBlock"]{gap:0!important;}
[data-testid="stAppDeployButton"]{display:none;}
iframe[title*="datascience_workspace"]{width:100%!important;border:0!important;}
</style>
""", unsafe_allow_html=True)


def secret(name, default):
    try:
        return str(st.secrets.get(name, default) or default)
    except Exception:
        return default


env_key, env_model = get_config()
if "premium_workspace" not in st.session_state:
    st.session_state.premium_workspace = Workspace()
    st.session_state.premium_reply = None
    st.session_state.premium_last_id = None

component = declare_component("datascience_workspace", path=str(ROOT / "cloud_ui"))
event = component(reply=st.session_state.premium_reply, key="dsgpt_workspace_v3", default=None)
if isinstance(event, dict) and isinstance(event.get("id"), str):
    if event["id"] != st.session_state.premium_last_id:
        st.session_state.premium_last_id = event["id"]
        st.session_state.premium_reply = st.session_state.premium_workspace.dispatch(
            event, secret("GROQ_API_KEY", env_key), secret("GROQ_MODEL", env_model),
            secret("TAVILY_API_KEY", os.getenv("TAVILY_API_KEY", ""))
        )
        st.rerun()
