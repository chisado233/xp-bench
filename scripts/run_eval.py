"""CLI entry point for XP-Bench: inference -> heterogeneous blind judge -> leaderboard & calibration report."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from xp_bench.judge import run_judge_stage
from xp_bench.providers import ProviderHub
from xp_bench.report import generate_report
from xp_bench.runner import load_dataset, run_inference_stage


def main() -> None:
    parser = argparse.ArgumentParser(description="Run XP-Bench roleplay evaluation pipeline")
    parser.add_argument(
        "--config",
        default="config/models.yaml",
        help="Path to model & judge YAML config (copy from config/models.example.yaml)",
    )
    parser.add_argument("--run-name", default="run_v1", help="Output subdirectory under results/")
    parser.add_argument("--stage", choices=["all", "infer", "judge", "report"], default="all")
    parser.add_argument("--models", nargs="*", default=None, help="Optional subset of tested model IDs")
    parser.add_argument("--judges", nargs="*", default=None, help="Optional subset of judge IDs for Stage 2")
    parser.add_argument("--attributes", nargs="*", default=None, help="Optional subset of attribute IDs")
    parser.add_argument(
        "--all-attributes",
        action="store_true",
        help="Evaluate all 36 active attributes (288 questions); default runs the 4-attribute MVP subset",
    )
    parser.add_argument("--limit-per-attr", type=int, default=None, help="Optional max questions per attribute")
    parser.add_argument(
        "--complete-only",
        action="store_true",
        help="For Stage 3 report, only include models with 100%% questions and all judges completed",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {cfg_path}. "
            "Copy config/models.example.yaml to config/models.yaml and set your API key env vars."
        )
    models_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    attr_specs, questions = load_dataset(
        ROOT / "dataset" / "v1",
        attribute_filter=args.attributes,
        limit_per_attr=args.limit_per_attr,
        all_attributes=args.all_attributes,
    )
    run_dir = ROOT / "results" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"=== XP-Bench [{args.run_name}] | config={cfg_path.name} | stage={args.stage} | "
        f"attrs={len(attr_specs)} | questions={len(questions)} | "
        f"simulator={models_cfg['simulator']['id']} ===",
        flush=True,
    )

    t0 = time.time()
    hub = ProviderHub(ROOT, models_cfg.get("provider_limits")) if args.stage in ("all", "infer", "judge") else None

    if args.stage in ("all", "infer"):
        print("\n>>> Stage 1: Inference & Anchored Multi-Turn Simulation", flush=True)
        infer_summary = run_inference_stage(
            models_cfg=models_cfg,
            attr_specs=attr_specs,
            questions=questions,
            run_dir=run_dir,
            hub=hub,
            model_filter=args.models,
        )
        print(f"Inference summary: {infer_summary}", flush=True)

    if args.stage in ("all", "judge"):
        print("\n>>> Stage 2: Heterogeneous Multi-Judge Blind Evaluation", flush=True)
        judge_summary = run_judge_stage(
            models_cfg=models_cfg,
            attr_specs=attr_specs,
            questions=questions,
            run_dir=run_dir,
            hub=hub,
            model_filter=args.models,
            judge_filter=args.judges,
        )
        print(f"Judge summary: {judge_summary}", flush=True)

    if args.stage in ("all", "report"):
        print("\n>>> Stage 3: Aggregating Leaderboard & Calibration Report", flush=True)
        json_path, md_path = generate_report(
            models_cfg=models_cfg,
            attr_specs=attr_specs,
            questions=questions,
            run_dir=run_dir,
            model_filter=args.models,
            complete_only=args.complete_only,
        )
        print(f"Leaderboard JSON: {json_path}", flush=True)
        print(f"Calibration Report: {md_path}", flush=True)

    print(f"\n=== Done in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
