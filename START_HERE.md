# Complete DataScienceGPT upgrade — Mac setup

This archive contains the complete merged application, not just backend files.
The top-level folder is DataScienceGPT_Backend_Upgrade, matching your existing
folder and installed .venv. Extract into Downloads using Terminal:

    unzip -o ~/Downloads/DataScienceGPT_Complete_Upgrade.zip -d ~/Downloads
    cd ~/Downloads/DataScienceGPT_Backend_Upgrade
    source .venv/bin/activate

Existing .venv and .env are not in the archive and will not be overwritten.
If no .venv exists, create it with python3 -m venv .venv and install requirements.
Use a valid Groq API key in the UI Settings or your existing .env.
The included .env.example contains no real keys. Do not commit credentials.

    ls app.py data/Data_Science_GenAI_Master_Roadmap_With_Definitions.zip
    PYTHONPATH=. python -m unittest discover -s tests -p test_backend_upgrade.py -v
    python -m streamlit run app.py

The tests and the README describe limitations. BACKEND_UPGRADE.md describes
the backend changes; the original Pro folder is NOT required with this complete
archive. Live provider response correctness, quota and real browser audio still
depend on your local configuration and service availability.
