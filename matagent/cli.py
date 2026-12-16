from __future__ import annotations

import argparse
import json

from .agent import MatAgent
from .evaluation import evaluate


def main() -> None:
    parser = argparse.ArgumentParser(prog="matagent")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="ask one natural-language materials question")
    ask.add_argument("query")
    sub.add_parser("evaluate", help="run the 120-task benchmark and save metrics")
    args = parser.parse_args()

    if args.command == "ask":
        result = MatAgent().ask(args.query)
        print(
            json.dumps(
                {
                    "tool": result.tool,
                    "success": result.success,
                    "payload": result.payload,
                    "error": result.error,
                    "latency_ms": round(result.latency_ms, 3),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(json.dumps(evaluate(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
