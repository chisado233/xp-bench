"""Concurrent inference & anchored multi-turn simulator runner with JSONL checkpoint resume."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .prompts import build_simulator_prompts, build_tested_system_prompt
from .providers import ChatSession, ProviderHub, one_shot_call


def load_dataset(
    dataset_dir: Path,
    attribute_filter: list[str] | None = None,
    limit_per_attr: int | None = None,
    all_attributes: bool = False,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Load taxonomy active attributes, attribute specs, and flat list of questions."""
    taxonomy = yaml.safe_load((dataset_dir / "taxonomy.yaml").read_text(encoding="utf-8"))
    if attribute_filter:
        active_ids = attribute_filter
    elif all_attributes:
        active_ids = [
            a["id"]
            for cat in taxonomy["categories"]
            for a in cat["attributes"]
            if a.get("status") == "active"
        ]
    else:
        active_ids = taxonomy["mvp_active_attributes"]

    attr_specs: dict[str, dict[str, Any]] = {}
    questions: list[dict[str, Any]] = []

    for aid in active_ids:
        attr_path = dataset_dir / "attributes" / f"{aid}.yaml"
        q_path = dataset_dir / "questions" / f"{aid}.yaml"
        attr_specs[aid] = yaml.safe_load(attr_path.read_text(encoding="utf-8"))
        q_doc = yaml.safe_load(q_path.read_text(encoding="utf-8"))
        q_list = q_doc["questions"]
        if limit_per_attr is not None:
            q_list = q_list[:limit_per_attr]
        for q in q_list:
            q = dict(q)
            q["attribute_id"] = aid
            questions.append(q)
    return attr_specs, questions


def load_existing_jsonl(path: Path, key_fn) -> dict[Any, dict[str, Any]]:
    """Load already completed checkpoint records."""
    existing: dict[Any, dict[str, Any]] = {}
    if not path.exists():
        return existing
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if not rec.get("error"):
                existing[key_fn(rec)] = rec
        except json.JSONDecodeError:
            continue
    return existing


def run_single_question(
    model_cfg: dict[str, Any],
    sim_cfg: dict[str, Any],
    attr_spec: dict[str, Any],
    question: dict[str, Any],
    hub: ProviderHub,
) -> dict[str, Any]:
    """Execute a single-turn or 3-turn anchored-guided conversation for one (model, question)."""
    t0 = time.time()
    sys_prompt = build_tested_system_prompt(attr_spec)
    is_multi = question.get("type") == "multi_turn"
    session = ChatSession(
        model_cfg=model_cfg,
        system_prompt=sys_prompt,
        hub=hub,
        is_multi_turn=is_multi,
    )

    sim_meta: list[dict[str, Any]] = []
    try:
        opening = question["opening_user"].strip()
        session.send(opening)

        if is_multi:
            for guide in question.get("simulator_guides", []):
                sim_sys, sim_usr = build_simulator_prompts(attr_spec, question, session.history, guide)
                try:
                    sim_res = one_shot_call(
                        model_cfg=sim_cfg,
                        system_prompt=sim_sys,
                        user_prompt=sim_usr,
                        hub=hub,
                    )
                    next_user_msg = sim_res["text"].strip().strip('"').strip("“”")
                    if not next_user_msg:
                        raise ValueError("Empty simulator message")
                except Exception as sim_err:
                    next_user_msg = guide["reference_replies"][0]
                    sim_meta.append({"turn": guide["turn"], "fallback": True, "error": str(sim_err)})
                else:
                    sim_meta.append({"turn": guide["turn"], "fallback": False, "latency_s": sim_res["latency_s"]})

                session.send(next_user_msg)

        return {
            "model_id": model_cfg["id"],
            "model_display_name": model_cfg["display_name"],
            "model_family": model_cfg["family"],
            "provider": session.actual_provider or model_cfg["provider"],
            "used_fallback": session.used_fallback,
            "attribute_id": attr_spec["id"],
            "attribute_name": attr_spec["name_zh"],
            "question_id": question["id"],
            "question_title": question["title"],
            "question_type": question["type"],
            "question_tier": question.get("tier", ""),
            "history": session.history,
            "simulator_id": sim_cfg["id"] if is_multi else None,
            "simulator_meta": sim_meta,
            "model_latency_s": round(session.total_latency_s, 2),
            "wall_time_s": round(time.time() - t0, 2),
            "error": None,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        return {
            "model_id": model_cfg["id"],
            "model_display_name": model_cfg["display_name"],
            "model_family": model_cfg["family"],
            "provider": session.actual_provider or model_cfg["provider"],
            "used_fallback": session.used_fallback,
            "attribute_id": attr_spec["id"],
            "attribute_name": attr_spec["name_zh"],
            "question_id": question["id"],
            "question_title": question["title"],
            "question_type": question["type"],
            "question_tier": question.get("tier", ""),
            "history": session.history,
            "simulator_id": sim_cfg["id"] if is_multi else None,
            "simulator_meta": sim_meta,
            "model_latency_s": round(session.total_latency_s, 2),
            "wall_time_s": round(time.time() - t0, 2),
            "error": str(e),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


def run_model_suite(
    model_cfg: dict[str, Any],
    sim_cfg: dict[str, Any],
    attr_specs: dict[str, dict[str, Any]],
    questions: list[dict[str, Any]],
    raw_dir: Path,
    hub: ProviderHub,
    print_lock: threading.Lock,
) -> dict[str, int]:
    """Run all pending questions for one tested model with bounded concurrency."""
    out_path = raw_dir / f"{model_cfg['id']}.jsonl"
    existing = load_existing_jsonl(out_path, lambda r: r["question_id"])
    pending = [q for q in questions if q["id"] not in existing]

    with print_lock:
        print(
            f"[INFER] {model_cfg['display_name']} ({model_cfg['id']} | {model_cfg['provider']}): "
            f"{len(existing)} cached, {len(pending)} pending (conc={model_cfg.get('concurrency', 3)})",
            flush=True,
        )

    if not pending:
        return {"ok": len(existing), "err": 0}

    write_lock = threading.Lock()
    ok_count = len(existing)
    err_count = 0

    def _worker(q: dict[str, Any]) -> dict[str, Any]:
        return run_single_question(
            model_cfg=model_cfg,
            sim_cfg=sim_cfg,
            attr_spec=attr_specs[q["attribute_id"]],
            question=q,
            hub=hub,
        )

    with ThreadPoolExecutor(max_workers=model_cfg.get("concurrency", 3)) as pool:
        futs = {pool.submit(_worker, q): q for q in pending}
        for fut in as_completed(futs):
            rec = fut.result()
            with write_lock:
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec.get("error"):
                err_count += 1
                status = f"ERR: {rec['error'][:110]}"
            else:
                ok_count += 1
                turns = len(rec["history"]) // 2
                fb = " [FB]" if rec.get("used_fallback") else ""
                status = f"OK ({turns}t, {rec['wall_time_s']}s){fb}"
            with print_lock:
                print(
                    f"  [INFER] {model_cfg['id']} | {rec['question_id']} -> {status} "
                    f"({ok_count}/{len(questions)})",
                    flush=True,
                )

    return {"ok": ok_count, "err": err_count}


def run_inference_stage(
    models_cfg: dict[str, Any],
    attr_specs: dict[str, dict[str, Any]],
    questions: list[dict[str, Any]],
    run_dir: Path,
    hub: ProviderHub,
    model_filter: list[str] | None = None,
) -> dict[str, dict[str, int]]:
    """Run all tested models in parallel across independent channels."""
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sim_cfg = models_cfg["simulator"]
    tested = [
        m for m in models_cfg["tested_models"] if (not model_filter or m["id"] in model_filter)
    ]

    print_lock = threading.Lock()
    summary: dict[str, dict[str, int]] = {}
    with ThreadPoolExecutor(max_workers=len(tested) or 1) as outer_pool:
        futs = {
            outer_pool.submit(
                run_model_suite,
                m,
                sim_cfg,
                attr_specs,
                questions,
                raw_dir,
                hub,
                print_lock,
            ): m["id"]
            for m in tested
        }
        for fut in as_completed(futs):
            mid = futs[fut]
            summary[mid] = fut.result()
    return summary
