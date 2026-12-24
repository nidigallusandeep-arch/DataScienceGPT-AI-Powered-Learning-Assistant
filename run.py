import argparse
import threading
import webbrowser
import uvicorn

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--port",
        type=int,
        default=8502
    )

    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"

    threading.Timer(
        2.0,
        lambda: webbrowser.open(url)
    ).start()

    uvicorn.run(
        "server:app",
        host="127.0.0.1",
        port=args.port,
        workers=1
    )