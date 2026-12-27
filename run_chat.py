"""Terminal chat: python run_chat.py"""
from getpass import getpass

from assistant import (
    get_config, load_roadmap, stream_answer, finish_answer, safe_error,
    LANGUAGES, STYLES,
)


def main():
    kb = load_roadmap()
    api_key, model = get_config()
    if not api_key:
        api_key = getpass("Enter your Groq API key (hidden): ").strip()
    print(f"DataScienceGPT · {kb.documents} sources · {kb.engine}")
    choices = list(LANGUAGES)
    for i, option in enumerate(choices, 1):
        print(f"{i}. {option}")
    selection = input("Language number [1]: ").strip()
    language = choices[int(selection)-1] if selection in {"1", "2", "3", "4"} else "English"
    style = "Detailed explanation"
    print("Type /exit to quit.")
    while True:
        try:
            question = input("\nAsk your question: ").strip()
            if question.lower() in {"/exit", "exit", "quit"}:
                break
            if not question:
                continue
            answer = ""
            sources = kb.retrieve(question, 3)
            for token in stream_answer(question, sources, api_key, model, language, style, max_tokens=3000):
                print(token, end="", flush=True)
                answer += token
            final, cited = finish_answer(answer, sources, language)
            # Terminal cannot reliably replace streamed text. Print metadata instead.
            if not cited:
                print("\n[General AI answer — not grounded in a cited roadmap passage.]")
            else:
                print("\n\nCited passages:")
                for row in cited:
                    print(f"[{row['id']}] {row['heading']} — {row['source']}")
            print()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
        except Exception as exc:
            print("\nIncomplete or unavailable:", safe_error(exc))


if __name__ == "__main__":
    main()
