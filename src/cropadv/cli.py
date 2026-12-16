"""Command line for the study, the search demo, and the local server."""

from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(prog="cropadv")
    sub = parser.add_subparsers(dest="cmd", required=True)
    study = sub.add_parser("eval", help="Train, score the held-out split, export the phone model")
    study.add_argument("--quick", action="store_true")
    sub.add_parser("train", help="Same as eval")
    search = sub.add_parser("search", help="Rank advisory cards")
    search.add_argument("query")
    serve = sub.add_parser("serve", help="Open the phone app on localhost")
    serve.add_argument("--port", type=int, default=8090)
    bracol = sub.add_parser("bracol", help="Train the phone model on the local BRACOL zip")
    bracol.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()

    if args.cmd in {"eval", "train"}:
        from cropadv.study import run_study

        summary = run_study(quick=getattr(args, "quick", False))
        print(json.dumps(summary["primary"], indent=2))
        return
    if args.cmd == "search":
        from cropadv.rag import Retriever

        hits = Retriever().search(args.query, limit=5)
        print(json.dumps(hits, ensure_ascii=False, indent=2))
        return
    if args.cmd == "bracol":
        from cropadv.leafnet import train_bracol

        train_bracol(epochs=args.epochs)
        return
    if args.cmd == "serve":
        import uvicorn

        from cropadv.api import build_app

        uvicorn.run(build_app(), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
