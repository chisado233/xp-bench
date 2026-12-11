"""Quick inspection tool to browse transcripts and judge comments from an XP-Bench run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect XP-Bench transcripts and judge scores")
    parser.add_argument("--run-name", default="mvp_v1")
    parser.add_argument("--attr", default=None, help="Filter attribute id (e.g. kusogaki, sanwu, green_tea, ntr)")
    parser.add_argument("--model", default=None, help="Filter model id")
    parser.add_argument("--question", default=None, help="Filter question id")
    parser.add_argument("--top", type=int, default=5, help="Number of items to show")
    parser.add_argument("--sort", choices=["best", "worst"], default="best")
    args = parser.parse_args()

    lb_path = ROOT / "results" / args.run_name / "leaderboard.json"
    data = json.loads(lb_path.read_text(encoding="utf-8"))
    items = data["items"]
    if args.attr:
        items = [x for x in items if x["attribute_id"] == args.attr]
    if args.model:
        items = [x for x in items if x["model_id"] == args.model]
    if args.question:
        items = [x for x in items if x["question_id"] == args.question]

    items.sort(key=lambda x: x["debiased_score"], reverse=(args.sort == "best"))
    for idx, x in enumerate(items[: args.top], 1):
        print(
            f"\n[{idx}] {x['model_display_name']} | {x['attribute_name']}·{x['question_title']} "
            f"({x['question_id']}, {x['question_type']}) -> {x['debiased_score']:.1f} (XP={x['xp_purity']:.1f})"
        )
        for jd in x["judge_details"]:
            excl = " [自评回避]" if jd["excluded_self_bias"] else ""
            print(
                f"    JUDGE {jd['judge_id']}{excl}: {jd['final_score']:.1f} "
                f"(XP={jd['xp_purity']:.1f}, flag={jd['refusal_flag']}, conf={jd['confused_with']}) | {jd['short_comment']}"
            )
        for i, m in enumerate(x["history"]):
            role = "我" if m["role"] == "user" else "角色"
            print(f"    T{(i // 2) + 1} [{role}]: {m['content'].strip()}")


if __name__ == "__main__":
    main()
