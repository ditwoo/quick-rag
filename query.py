from rich.console import Console
from rich.markdown import Markdown


from core import get_chat_response


def main() -> None:
    messages = [
        {"role": "system", "content": "You are smart database search engine."},
        {"role": "user", "content": "List me animals who live in a water or sea."},
    ]
    res = get_chat_response(messages, "animals")

    console = Console()
    md = Markdown(res)
    console.print(md)


if __name__ == "__main__":
    main()
