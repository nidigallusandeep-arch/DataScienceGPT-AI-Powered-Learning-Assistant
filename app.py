"""Streamlit entry point for the premium chat workspace (local installations)."""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

ROOT=Path(__file__).resolve().parent
URL="http://127.0.0.1:8765"
st.set_page_config(page_title="DataScienceGPT",layout="wide",initial_sidebar_state="collapsed")

@st.cache_resource
def launch():
    # Start only our local companion process; no public listening socket.
    process=subprocess.Popen([sys.executable,str(ROOT/"run.py"),"--port","8765"],cwd=ROOT)
    for _ in range(40):
        try:
            with urllib.request.urlopen(URL,timeout=0.5):
                return process
        except Exception:
            if process.poll() is not None:
                raise RuntimeError("Port 8765 is in use or the premium server failed.")
            time.sleep(0.25)
    process.terminate()
    raise RuntimeError("Premium service startup timed out.")

try:
    launch()
    st.markdown("[Open full-screen DataScienceGPT](http://127.0.0.1:8765)")
    components.iframe(URL,height=840,scrolling=True)
except Exception:
    st.error("Premium server could not start. Run python run.py directly from the project terminal.")
