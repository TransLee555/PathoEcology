from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vqa.answers.source_display import answer_prose
from vqa.planning.conversation import CAPABILITIES
from vqa.service import DialogueSession as ConversationSession


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--case-bundle", "--case-bundle-json", dest="case_bundle", type=Path, required=True
    )
    ap.add_argument("--question")
    ap.add_argument("--output-json", type=Path)
    ap.add_argument("--no-llm-planner", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--selected-region-id")
    ap.add_argument("--selected-patch-index", type=int)
    args = ap.parse_args(argv)
    session = ConversationSession(
        args.case_bundle, use_llm_planner=False if args.no_llm_planner else None
    )

    def ask(q):
        result = session.ask(
            q,
            selected_region_id=args.selected_region_id,
            selected_patch_index=args.selected_patch_index,
        )
        print("PathoEcology > " + answer_prose(result["answer"]))
        if args.debug:
            print(
                json.dumps(
                    {
                        "planner": result["planner"],
                        "answerability": result["answerability"],
                        "validation": result.get("factual_validation"),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
        if args.output_json:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    if args.question:
        ask(args.question)
        return
    print(
        (
            "PathoEcology > Local case questions./help for help. /clear to clear context. exit / "
            "quit / Exit to quit."
        )
    )
    while True:
        try:
            q = input("User > ").strip()
            if q.casefold() in {"exit", "quit"}:
                break
            if not q:
                continue
            if q == "/help":
                print(CAPABILITIES)
                continue
            if q == "/clear":
                session.clear()
                print("Context cleared.")
                continue
            if q == "/state":
                print(json.dumps(session.state.to_dict(), ensure_ascii=False, indent=2))
                continue
            if q == "/evidence":
                print(
                    json.dumps(
                        (session.last_result or {}).get("claims", []), ensure_ascii=False, indent=2
                    )
                )
                continue
            ask(q)
        except (EOFError, KeyboardInterrupt):
            print("\nExit.")
            break
        except Exception:
            print("Unable to complete this request.")
            if args.debug:
                import traceback

                traceback.print_exc()


if __name__ == "__main__":
    main()
