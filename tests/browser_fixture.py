"""Local test server only. Production run.py never imports this module."""
import sys
import time
from tempfile import TemporaryDirectory
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from server import create_app
import uvicorn

def fixture(question,sources,history,key,model,language,style):
    for token in ["## Python overview\n\n","Python is a **programming language**. [S1]\n\n",
                  "```python\n","def example():\n","    return 42\n","```\n",
                  "\n- Readable syntax\n- Large ecosystem\n","\n| A | B |\n|---|---|\n| 1 | 2 |\n"]:
        time.sleep(.25)
        yield token

if __name__=="__main__":
    with TemporaryDirectory() as temp:
        uvicorn.run(create_app(temp,stream_factory=fixture),host="127.0.0.1",port=8766,log_level="warning")
