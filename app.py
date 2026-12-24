"""Streamlit Community Cloud entrypoint for the original premium workspace."""

import os
import re
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component

from cloud_bridge import dispatch, error

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="DataScienceGPT – Learning Workspace",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Remove outer Streamlit paddings, leaving the original responsive workspace.
# Trusted CSS only; messages are rendered safely inside the component.
st.markdown("""
<style>
[data-testid="stMainBlockContainer"], .block-container {
    max-width: 100% !important;
    padding: 0 !important;
}
[data-testid="stHeader"] {
    height: 0 !important;
    background: transparent !important;
}
[data-testid="stAppDeployButton"] { display: none; }
[data-testid="stVerticalBlock"] { gap: 0 !important; }
iframe[title*="premium_workspace"] {
    width: 100% !important;
    height: calc(100dvh - 4px) !important;
    border: 0 !important;
}
</style>
""",unsafe_allow_html=True)


def secret(name,default=""):
    value=os.getenv(name)
    if value:
        return value
    try:
        return str(st.secrets.get(name,default))
    except Exception:
        return default


@st.cache_resource
def backend():
    # This is an in-process Python ASGI application, not a network server.
    # No subprocess, localhost iframe, tunnel, or additional exposed port.
    from server import create_app
    return create_app(ROOT/"runtime"/"streamlit_cloud")


premium_workspace=declare_component(
    "premium_workspace",
    path=str(ROOT/"cloud_ui"),
)

if "cloud_reply" not in st.session_state:
    st.session_state.cloud_reply=None
if "cloud_last_id" not in st.session_state:
    st.session_state.cloud_last_id=None
if "cloud_owner" not in st.session_state:
    st.session_state.cloud_owner=None

event=premium_workspace(
    reply=st.session_state.cloud_reply,
    key="dsgpt_premium_cloud_workspace",
    default=None,
)

# The same keyed component stays mounted while Streamlit reruns the script.
# Each event receives exactly one response. Secrets are never component args.
if isinstance(event,dict):
    request_id=event.get("id")
    if isinstance(request_id,str) and request_id!=st.session_state.cloud_last_id:
        st.session_state.cloud_last_id=request_id
        owner=event.get("owner")
        if not isinstance(owner,str) or not re.fullmatch(r"[a-f0-9]{32}",owner):
            st.session_state.cloud_reply=error(request_id,403,"Invalid browser session.")
        else:
            if st.session_state.cloud_owner is None:
                st.session_state.cloud_owner=owner
            if st.session_state.cloud_owner!=owner:
                st.session_state.cloud_reply=error(request_id,403,"Browser session changed. Reload the page.")
            else:
                st.session_state.cloud_reply=dispatch(
                    backend(),
                    event,
                    owner,
                    server_api_key=secret("GROQ_API_KEY"),
                    default_model=secret("GROQ_MODEL","openai/gpt-oss-20b"),
                )
        st.rerun()
