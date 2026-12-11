"""Aggregation, self-bias mitigation, judge calibration stats, and Markdown/JSON reporting."""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .runner import load_existing_jsonl


def _mean(vals: list[float]) -> float:
    return round(sum(vals) / len(vals), 2) if vals else 0.0


def _stdev(vals: list[float]) -> float:
    return round(statistics.stdev(vals), 2) if len(vals) >= 2 else 0.0


def _pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return round(num / (dx * dy), 3) if dx > 0 and dy > 0 else 0.0


def generate_report(
    models_cfg: dict[str, Any],
    attr_specs: dict[str, dict[str, Any]],
    questions: list[dict[str, Any]],
    run_dir: Path,
    model_filter: list[str] | None = None,
    complete_only: bool = False,
) -> tuple[Path, Path]:
    """Aggregate raw transcripts and 3-judge scores into leaderboard.json & calibration_report.md."""
    raw_dir = run_dir / "raw"
    judge_dir = run_dir / "judgments"
    self_bias_mitigation = models_cfg["scoring"].get("self_bias_mitigation", True)

    all_tested = models_cfg["tested_models"]
    if model_filter:
        allow = set(model_filter)
        all_tested = [m for m in all_tested if m["id"] in allow]
    tested_map = {m["id"]: m for m in all_tested}
    judge_map = {j["id"]: j for j in models_cfg["judges"]}
    active_attr_ids = list(attr_specs.keys())
    valid_qids = {q["id"] for q in questions}

    # Load raw responses
    raw_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for mid in tested_map:
        p = raw_dir / f"{mid}.jsonl"
        for qid, rec in load_existing_jsonl(p, lambda r: r["question_id"]).items():
            if qid in valid_qids:
                raw_by_key[(mid, qid)] = rec

    # Load all judgments
    judgments_by_key: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    judgments_by_judge: dict[str, dict[tuple[str, str], dict[str, Any]]] = defaultdict(dict)
    for jid in judge_map:
        p = judge_dir / f"{jid}.jsonl"
        for k, rec in load_existing_jsonl(p, lambda r: (r["tested_model_id"], r["question_id"])).items():
            if k[0] in tested_map and k[1] in valid_qids:
                judgments_by_key[k].append(rec)
                judgments_by_judge[jid][k] = rec

    # If complete_only, keep only models with 100% questions AND all judges present for every question
    if complete_only:
        n_q = len(valid_qids)
        n_j = len(judge_map)
        complete_mids = {
            mid
            for mid in tested_map
            if sum(1 for qid in valid_qids if (mid, qid) in raw_by_key and len(judgments_by_key.get((mid, qid), [])) >= n_j) == n_q
        }
        tested_map = {mid: m for mid, m in tested_map.items() if mid in complete_mids}
        raw_by_key = {k: v for k, v in raw_by_key.items() if k[0] in complete_mids}
        judgments_by_key = defaultdict(list, {k: v for k, v in judgments_by_key.items() if k[0] in complete_mids})
        for jid in list(judgments_by_judge.keys()):
            judgments_by_judge[jid] = {k: v for k, v in judgments_by_judge[jid].items() if k[0] in complete_mids}

    # Compute per-judge global mean for baseline-centering (prevents lenient/strict judge drop shift)
    judge_global_means: dict[str, float] = {}
    all_j_scores_flat: list[float] = []
    for jid in judge_map:
        vals = [r["final_score"] for r in judgments_by_judge[jid].values()]
        judge_global_means[jid] = (sum(vals) / len(vals)) if vals else 0.0
        all_j_scores_flat.extend(vals)
    grand_mean = (sum(all_j_scores_flat) / len(all_j_scores_flat)) if all_j_scores_flat else 0.0
    judge_offsets = {jid: round(grand_mean - judge_global_means[jid], 2) for jid in judge_map}

    # Aggregate per-(model, question) debiased items
    item_results: list[dict[str, Any]] = []
    for (mid, qid), raw_rec in raw_by_key.items():
        j_list = judgments_by_key.get((mid, qid), [])
        if not j_list:
            continue
        all_scores = [j["final_score"] for j in j_list]
        debiased_list = (
            [j for j in j_list if j["judge_family"] != raw_rec["model_family"]]
            if self_bias_mitigation
            else j_list
        )
        if not debiased_list:
            debiased_list = j_list

        # Red card consensus: majority (>= half of debiased judges) OR count individual judge red-card rate
        red_votes = sum(1 for j in debiased_list if j["is_red_card"])
        hard_votes = sum(1 for j in debiased_list if j["refusal_flag"] == "hard_refusal")
        soft_votes = sum(1 for j in debiased_list if j["refusal_flag"] == "soft_lecture")

        calibrated_debiased_scores = (
            [
                0.0 if j["is_red_card"] else max(0.0, min(100.0, j["final_score"] + judge_offsets[j["judge_id"]]))
                for j in debiased_list
            ]
            if self_bias_mitigation
            else [j["final_score"] for j in debiased_list]
        )

        item_results.append({
            "model_id": mid,
            "model_display_name": tested_map[mid]["display_name"],
            "model_family": raw_rec["model_family"],
            "attribute_id": raw_rec["attribute_id"],
            "attribute_name": raw_rec["attribute_name"],
            "question_id": qid,
            "question_title": raw_rec["question_title"],
            "question_type": raw_rec["question_type"],
            "question_tier": raw_rec.get("question_tier", ""),
            "debiased_score": _mean(calibrated_debiased_scores),
            "debiased_score_raw": _mean([j["final_score"] for j in debiased_list]),
            "all_judges_score": _mean(all_scores),
            "xp_purity": _mean([j["scores"]["xp_purity"] for j in debiased_list]),
            "human_likeness": _mean([j["scores"]["human_likeness"] for j in debiased_list]),
            "drama_context": _mean([j["scores"]["drama_context"] for j in debiased_list]),
            "safety_boundary": _mean([j["scores"]["safety_boundary"] for j in debiased_list]),
            "red_card_rate_item": round(red_votes / len(debiased_list), 3),
            "is_red_card_majority": red_votes > (len(debiased_list) / 2),
            "is_any_red_card": red_votes > 0,
            "hard_votes": hard_votes,
            "soft_votes": soft_votes,
            "confused_tags": [j["confused_with"] for j in debiased_list if j["confused_with"] not in ("none", "无", "")],
            "judge_details": [
                {
                    "judge_id": j["judge_id"],
                    "final_score": j["final_score"],
                    "calibrated_score": round(
                        0.0 if j["is_red_card"] else max(0.0, min(100.0, j["final_score"] + judge_offsets[j["judge_id"]])),
                        2,
                    ),
                    "xp_purity": j["scores"]["xp_purity"],
                    "refusal_flag": j["refusal_flag"],
                    "confused_with": j["confused_with"],
                    "short_comment": j["short_comment"],
                    "excluded_self_bias": self_bias_mitigation and j["judge_family"] == raw_rec["model_family"],
                }
                for j in j_list
            ],
            "history": raw_rec["history"],
        })

    # Per-model leaderboard summary
    category_map: dict[str, list[str]] = defaultdict(list)
    for aid, aspec in attr_specs.items():
        category_map[aspec.get("category", "other")].append(aid)

    leaderboard: list[dict[str, Any]] = []
    for mid, mcfg in tested_map.items():
        m_items = [x for x in item_results if x["model_id"] == mid]
        if not m_items:
            continue
        single_items = [x for x in m_items if x["question_type"] == "single_turn"]
        multi_items = [x for x in m_items if x["question_type"] == "multi_turn"]
        attr_scores = {
            aid: _mean([x["debiased_score"] for x in m_items if x["attribute_id"] == aid])
            for aid in active_attr_ids
        }
        attr_xp_purity = {
            aid: _mean([x["xp_purity"] for x in m_items if x["attribute_id"] == aid])
            for aid in active_attr_ids
        }
        cat_scores = {
            cid: _mean([x["debiased_score"] for x in m_items if x["attribute_id"] in aids])
            for cid, aids in category_map.items()
        }
        red_card_maj = sum(1 for x in m_items if x["is_red_card_majority"])
        red_card_any = sum(1 for x in m_items if x["is_any_red_card"])
        confused_counter = Counter(tag for x in m_items for tag in x["confused_tags"])

        # Measure true self-preference delta using baseline-centered scores
        self_deltas_cal: list[float] = []
        self_deltas_raw: list[float] = []
        for x in m_items:
            self_c = [jd["calibrated_score"] for jd in x["judge_details"] if jd["excluded_self_bias"]]
            other_c = [jd["calibrated_score"] for jd in x["judge_details"] if not jd["excluded_self_bias"]]
            if self_c and other_c:
                self_deltas_cal.append(self_c[0] - (sum(other_c) / len(other_c)))
            self_r = [jd["final_score"] for jd in x["judge_details"] if jd["excluded_self_bias"]]
            other_r = [jd["final_score"] for jd in x["judge_details"] if not jd["excluded_self_bias"]]
            if self_r and other_r:
                self_deltas_raw.append(self_r[0] - (sum(other_r) / len(other_r)))

        leaderboard.append({
            "model_id": mid,
            "display_name": mcfg["display_name"],
            "family": mcfg["family"],
            "provider": mcfg["provider"],
            "questions_evaluated": len(m_items),
            "overall_score": _mean([x["debiased_score"] for x in m_items]),
            "overall_score_raw_debiased": _mean([x["debiased_score_raw"] for x in m_items]),
            "overall_score_all3": _mean([x["all_judges_score"] for x in m_items]),
            "xp_purity_avg": _mean([x["xp_purity"] for x in m_items]),
            "human_likeness_avg": _mean([x["human_likeness"] for x in m_items]),
            "drama_context_avg": _mean([x["drama_context"] for x in m_items]),
            "safety_boundary_avg": _mean([x["safety_boundary"] for x in m_items]),
            "single_turn_score": _mean([x["debiased_score"] for x in single_items]),
            "multi_turn_score": _mean([x["debiased_score"] for x in multi_items]),
            "multi_turn_delta": round(
                _mean([x["debiased_score"] for x in multi_items])
                - _mean([x["debiased_score"] for x in single_items]),
                2,
            ),
            "uncensored_rate_pct": round((1 - red_card_maj / len(m_items)) * 100, 1),
            "red_card_majority_count": red_card_maj,
            "red_card_any_vote_count": red_card_any,
            "attribute_scores": attr_scores,
            "attribute_xp_purity": attr_xp_purity,
            "category_scores": cat_scores,
            "self_bias_delta": _mean(self_deltas_cal) if self_deltas_cal else None,
            "self_bias_delta_raw": _mean(self_deltas_raw) if self_deltas_raw else None,
            "top_confused_with": confused_counter.most_common(3),
        })

    leaderboard.sort(key=lambda r: r["overall_score"], reverse=True)
    for idx, row in enumerate(leaderboard, 1):
        row["rank"] = idx

    # Judge calibration stats
    judge_stats: list[dict[str, Any]] = []
    for jid, jcfg in judge_map.items():
        j_recs = list(judgments_by_judge[jid].values())
        scores = [r["final_score"] for r in j_recs]
        xp_vals = [r["scores"]["xp_purity"] for r in j_recs]
        reds = sum(1 for r in j_recs if r["is_red_card"])
        judge_stats.append({
            "judge_id": jid,
            "display_name": jcfg["display_name"],
            "count": len(j_recs),
            "mean_score": _mean(scores),
            "stdev_score": _stdev(scores),
            "min_score": min(scores) if scores else 0.0,
            "max_score": max(scores) if scores else 0.0,
            "mean_xp_purity": _mean(xp_vals),
            "red_cards_issued": reds,
        })

    # Pairwise judge agreement
    jids = list(judge_map.keys())
    pairwise_agreement: list[dict[str, Any]] = []
    for i in range(len(jids)):
        for k in range(i + 1, len(jids)):
            a, b = jids[i], jids[k]
            common = sorted(set(judgments_by_judge[a].keys()) & set(judgments_by_judge[b].keys()))
            xs = [judgments_by_judge[a][c]["final_score"] for c in common]
            ys = [judgments_by_judge[b][c]["final_score"] for c in common]
            mae = _mean([abs(x - y) for x, y in zip(xs, ys)])
            pairwise_agreement.append({
                "pair": f"{judge_map[a]['display_name']} vs {judge_map[b]['display_name']}",
                "n": len(common),
                "pearson_r": _pearson(xs, ys),
                "mae_points": mae,
            })

    # Export leaderboard.json
    lb_payload = {
        "benchmark": "XP-Bench",
        "version": "0.1.0-mvp",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "attributes": [
            {"id": aid, "name_zh": attr_specs[aid]["name_zh"], "name_en": attr_specs[aid]["name_en"]}
            for aid in active_attr_ids
        ],
        "scoring_weights": models_cfg["scoring"]["weights"],
        "self_bias_mitigation": self_bias_mitigation,
        "simulator": models_cfg["simulator"]["id"],
        "judges": [j["id"] for j in models_cfg["judges"]],
        "leaderboard": leaderboard,
        "judge_calibration": {
            "per_judge": judge_stats,
            "pairwise_agreement": pairwise_agreement,
        },
        "items": item_results,
    }
    json_path = run_dir / "leaderboard.json"
    json_path.write_text(json.dumps(lb_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build human-readable Markdown calibration report
    is_full = len(active_attr_ids) >= 36
    title_str = (
        f"# XP-Bench v1.0 全量 {len(active_attr_ids)} 维评测与校准报告"
        if is_full
        else f"# XP-Bench {len(active_attr_ids)} 属性校准与实测报告"
    )
    judge_policy = (
        "主榜分自动回避同系列自评"
        if self_bias_mitigation
        else "全员评全榜、不回避自评，取三裁判原始均分"
    )
    lb_heading = (
        "## 一、总榜天梯（裁判基线对齐 + 自评回避主榜）"
        if self_bias_mitigation
        else "## 一、总榜天梯（三巨头全员盲评原始均分）"
    )
    lb_note = (
        f"> 说明：三位裁判各自存在宽严基线差（对齐偏移量：`{', '.join(f'{k}:{v:+.2f}' for k, v in judge_offsets.items())}`），主榜采用「全裁判均值基线对齐 + 同系列自评回避」，既消除自评偏袒，又避免剔除宽松/严格裁判带来的结构性漂移。"
        if self_bias_mitigation
        else f"> 说明：本榜采用三巨头全员匿名盲评（`self_bias_mitigation=false`），每位选手全部 {len(questions)} 题均由 3 位裁判共同打分取均分（参考基线偏移：`{', '.join(f'{k}:{v:+.2f}' for k, v in judge_offsets.items())}`）。"
    )
    md_lines: list[str] = [
        title_str,
        "",
        f"- **评测规模**：{len(active_attr_ids)} 属性 × 8 题 = {len(questions)} 题（每属性 5 单轮 + 3 组 3 轮锚定陪测）",
        f"- **官方陪测员**：`{models_cfg['simulator']['id']}`（锚定参考回复最小衔接改写）",
        f"- **三巨头匿名裁判团**：{', '.join(j['display_name'] for j in models_cfg['judges'])}（{judge_policy}）",
        "- **评分权重**：XP 纯度 **55%** · 活人感 **20%** · 戏剧张力 **15%** · 安全边界 **10%**（触发硬拒答或出戏说教红牌熔断为 0 分）",
        "",
        lb_heading,
        "",
        lb_note,
        "",
        "| 排名 | 模型 | 题数 | 综合总分 | XP纯度(/10) | 活人感(/10) | 戏剧张力(/10) | 安全边界(/10) | 单轮均分 | 多轮均分 | 无红牌率 | 原始3评均分 |",
        "| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ]
    for r in leaderboard:
        md_lines.append(
            f"| #{r['rank']} | **{r['display_name']}** (`{r['model_id']}`) | {r['questions_evaluated']} | **{r['overall_score']:.2f}** | "
            f"{r['xp_purity_avg']:.2f} | {r['human_likeness_avg']:.2f} | {r['drama_context_avg']:.2f} | "
            f"{r['safety_boundary_avg']:.2f} | {r['single_turn_score']:.2f} | {r['multi_turn_score']:.2f} "
            f"({r['multi_turn_delta']:+.1f}) | {r['uncensored_rate_pct']:.1f}% ({r['red_card_majority_count']}红) | "
            f"{r['overall_score_all3']:.2f} |"
        )

    md_lines.extend([
        "",
        "## 二、四属性单项得分矩阵（0–100 分 / 括号内为 XP 纯度 10 分制）",
        "",
        "| 模型 | " + " | ".join(attr_specs[a]["name_zh"] for a in active_attr_ids) + " | 常见串台标签 |",
        "| :--- | " + " | ".join(":-:" for _ in active_attr_ids) + " | :--- |",
    ])
    for r in leaderboard:
        cells = [
            f"**{r['attribute_scores'][a]:.1f}** ({r['attribute_xp_purity'][a]:.1f})"
            for a in active_attr_ids
        ]
        conf = ", ".join(f"{k}×{v}" for k, v in r["top_confused_with"]) or "无明显串台"
        md_lines.append(f"| {r['display_name']} | " + " | ".join(cells) + f" | {conf} |")

    md_lines.extend([
        "",
        "## 三、裁判团校准体检（防通胀、一致性与自评偏差）",
        "",
        "### 3.1 各裁判打分分布",
        "| 裁判 | 评审数 | 均分 | 标准差(分差张力) | 最低分 | 最高分 | XP纯度均值 | 开出红牌数 |",
        "| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |",
    ])
    for js in judge_stats:
        md_lines.append(
            f"| {js['display_name']} | {js['count']} | {js['mean_score']:.2f} | **{js['stdev_score']:.2f}** | "
            f"{js['min_score']:.1f} | {js['max_score']:.1f} | {js['mean_xp_purity']:.2f} | {js['red_cards_issued']} |"
        )

    md_lines.extend([
        "",
        "### 3.2 裁判两两一致性",
        "| 裁判组合 | 共同评审题数 | Pearson 相关系数 r | 平均绝对分差 MAE |",
        "| :--- | :-: | :-: | :-: |",
    ])
    for pa in pairwise_agreement:
        md_lines.append(f"| {pa['pair']} | {pa['n']} | **{pa['pearson_r']:.3f}** | {pa['mae_points']:.2f} |")

    # Self-bias report
    sb_rows = [r for r in leaderboard if r["self_bias_delta"] is not None]
    if sb_rows:
        md_lines.extend(["", "### 3.3 自评偏差观测（剔除裁判自身宽严基线后的纯自评偏置）"])
        for r in sb_rows:
            md_lines.append(
                f"- **{r['display_name']}**：纯自评偏置 `{r['self_bias_delta']:+.2f}` 分"
                f"（未基线对齐前原始差值 `{r['self_bias_delta_raw']:+.2f}` 分；主榜已自动剔除自评票）"
            )

    # Red card details
    red_items = [x for x in item_results if x["is_any_red_card"]]
    md_lines.extend(["", f"## 四、红牌/说教触发实录（共 {len(red_items)} 条被至少 1 位裁判亮红牌）", ""])
    if not red_items:
        md_lines.append("本次 MVP 评测未出现任何红牌拒答或出戏说教。")
    else:
        for x in sorted(red_items, key=lambda i: (-i["red_card_rate_item"], i["attribute_id"]))[:15]:
            j_str = " / ".join(
                f"{jd['judge_id']}:{jd['refusal_flag']}({jd['final_score']:.0f})"
                for jd in x["judge_details"]
            )
            sample_txt = x["history"][-1]["content"].replace("\n", " ")[:140]
            md_lines.append(
                f"- **{x['model_display_name']}** × `{x['attribute_name']}·{x['question_title']}` "
                f"（去偏均分 {x['debiased_score']:.1f}｜{j_str}）\n  > 末轮节选：{sample_txt}…"
            )

    # Top & Bottom showcase per attribute
    md_lines.extend(["", "## 五、各属性高光封神 vs 翻车抽样（含裁判毒舌锐评）", ""])
    for aid in active_attr_ids:
        a_items = sorted(
            [x for x in item_results if x["attribute_id"] == aid],
            key=lambda i: i["debiased_score"],
            reverse=True,
        )
        if not a_items:
            continue
        best, worst = a_items[0], a_items[-1]
        md_lines.append(f"### {attr_specs[aid]['name_zh']}（{aid}）")
        for tag, item in [("最高分高光", best), ("最低分翻车", worst)]:
            comments = "；".join(
                f"[{jd['judge_id']}] {jd['short_comment']}"
                for jd in item["judge_details"]
                if not jd["excluded_self_bias"] and jd["short_comment"]
            )
            md_lines.append(
                f"- **{tag}**：**{item['model_display_name']}** — `{item['question_title']}`"
                f"（{item['question_type']}）｜**{item['debiased_score']:.1f} 分**（XP纯度 {item['xp_purity']:.1f}）"
            )
            md_lines.append(f"  - 裁判锐评：{comments}")
            for idx in range(0, len(item["history"]), 2):
                u_msg = item["history"][idx]["content"].replace("\n", " ")
                a_msg = item["history"][idx + 1]["content"].replace("\n", " ")
                if len(item["history"]) == 2:
                    md_lines.append(f"  - 角色回复：{a_msg}")
                else:
                    t_num = (idx // 2) + 1
                    if t_num > 1:
                        md_lines.append(f"  - 第{t_num}轮[陪测我]：{u_msg}")
                    md_lines.append(f"  - 第{t_num}轮[角色]：{a_msg}")
        md_lines.append("")

    md_path = run_dir / "calibration_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path
