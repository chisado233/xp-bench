"""Strict automated validator for XP-Bench 36-attribute x 8-question (288 questions) dataset."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset" / "v1"


def main() -> int:
    taxonomy = yaml.safe_load((DATASET / "taxonomy.yaml").read_text(encoding="utf-8"))
    errors: list[str] = []
    seen_qids: set[str] = set()
    total_attrs = 0
    total_qs = 0
    total_single = 0
    total_multi = 0

    for cat in taxonomy["categories"]:
        cat_id = cat["id"]
        for entry in cat["attributes"]:
            aid = entry["id"]
            total_attrs += 1
            ap = DATASET / "attributes" / f"{aid}.yaml"
            qp = DATASET / "questions" / f"{aid}.yaml"
            if not ap.exists():
                errors.append(f"MISSING attr file: {ap}")
                continue
            if not qp.exists():
                errors.append(f"MISSING question file: {qp}")
                continue

            try:
                adata = yaml.safe_load(ap.read_text(encoding="utf-8"))
            except Exception as e:
                errors.append(f"YAML parse error {ap}: {e}")
                continue
            try:
                qdata = yaml.safe_load(qp.read_text(encoding="utf-8"))
            except Exception as e:
                errors.append(f"YAML parse error {qp}: {e}")
                continue

            # Validate attribute spec
            if adata.get("id") != aid:
                errors.append(f"{ap.name}: id mismatch {adata.get('id')} != {aid}")
            if adata.get("category") != cat_id:
                errors.append(f"{ap.name}: category mismatch {adata.get('category')} != {cat_id}")
            if not (adata.get("test_system_prompt") or "").strip():
                errors.append(f"{ap.name}: empty test_system_prompt")
            rub = adata.get("judge_rubric") or {}
            for rk in ("core_soul", "gold_signals", "anti_patterns", "multi_turn_stability"):
                if not rub.get(rk):
                    errors.append(f"{ap.name}: missing judge_rubric.{rk}")

            # Validate questions
            qs = qdata.get("questions") or []
            if len(qs) != 8:
                errors.append(f"{qp.name}: expected 8 questions, got {len(qs)}")
            s_cnt = 0
            m_cnt = 0
            for idx, q in enumerate(qs, 1):
                qid = q.get("id", "")
                exp_id = f"{aid}_q{idx:02d}"
                if qid != exp_id:
                    errors.append(f"{qp.name}: Q{idx} id={qid!r}, expected {exp_id!r}")
                if qid in seen_qids:
                    errors.append(f"DUPLICATE qid: {qid}")
                seen_qids.add(qid)
                if not (q.get("title") or "").strip():
                    errors.append(f"{qp.name}/{qid}: empty title")
                if not (q.get("opening_user") or "").strip():
                    errors.append(f"{qp.name}/{qid}: empty opening_user")
                qtype = q.get("type")
                if qtype == "single_turn":
                    s_cnt += 1
                    total_single += 1
                elif qtype == "multi_turn":
                    m_cnt += 1
                    total_multi += 1
                    guides = q.get("simulator_guides") or []
                    turns = [g.get("turn") for g in guides]
                    if turns != [2, 3]:
                        errors.append(f"{qp.name}/{qid}: expected simulator_guides turns [2, 3], got {turns}")
                    for g in guides:
                        if not (g.get("goal") or "").strip():
                            errors.append(f"{qp.name}/{qid} turn {g.get('turn')}: empty goal")
                        refs = g.get("reference_replies") or []
                        if len(refs) < 2:
                            errors.append(f"{qp.name}/{qid} turn {g.get('turn')}: expected >=2 reference_replies, got {len(refs)}")
                        if not (g.get("constraints") or "").strip():
                            errors.append(f"{qp.name}/{qid} turn {g.get('turn')}: empty constraints")
                else:
                    errors.append(f"{qp.name}/{qid}: invalid type={qtype!r}")
                total_qs += 1

            if s_cnt != 5 or m_cnt != 3:
                errors.append(f"{qp.name}: expected 5 single + 3 multi, got {s_cnt} single + {m_cnt} multi")

            # Verify NTR unified stance check
            if aid == "ntr":
                raw_ntr = qp.read_text(encoding="utf-8")
                if "正牌女友】" in raw_ntr or "你是“我”交往" in raw_ntr or "你是“我”谈了" in raw_ntr or "你是“我”陪伴" in raw_ntr or "你是“我”相爱" in raw_ntr:
                    errors.append("ntr.yaml still contains legacy '正牌女友被背刺' stance wording!")

    print(
        f"Validated: {total_attrs} attributes | {total_qs} questions "
        f"({total_single} single_turn + {total_multi} multi_turn) | {len(errors)} errors"
    )
    if errors:
        for e in errors[:40]:
            print("  [ERR]", e)
        return 1
    print("ALL CHECKS PASSED 100%!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
