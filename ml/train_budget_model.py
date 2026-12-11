"""
Train and evaluate the Phase 23A budget models from the ORIGINAL CSV (read-only; MongoDB is not needed).

    python ml/train_budget_model.py                 # full dataset (a few minutes)
    python ml/train_budget_model.py --fast --limit 4000   # quick smoke run

Writes ml/artifacts/budget_{fixed,hourly}.joblib (+ _meta.json) and reports/budget_model_evaluation.{json,md}.
Every number in the report is computed here; nothing is typed in by hand.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.budget_model import KINDS, load_frames, save_kind, train_kind  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def render_markdown(report):
    lines = ["# Budget prediction - model evaluation (Phase 23A)", "",
             f"Generated {report['generated_at']} from `{report['source']}` ({report['rows_in_csv']} rows). "
             "All numbers below were computed by `ml/train_budget_model.py` on a held-out 20 % test split "
             f"(seed {report['seed']}). Amounts are **USD** (fixed price) and **USD per hour** (hourly); the two are never mixed.", ""]
    for kind in KINDS:
        r = report["kinds"].get(kind)
        if not r:
            continue
        d, t, b = r["data"], r["final_test"], r["baseline_median"]["test"]
        lines += [f"## {kind.title()} ({r['unit']})", "",
                  f"Rows used: {d['rows_used']} of {d['rows_before']} (excluded {d['excluded_below_minimum']} below the minimum of "
                  f"{d['minimum']} and {d['excluded_above_cap']} above the {d['cap_percentile']}th percentile cap of {d['cap_value']}). "
                  f"Split: train {r['split']['train']} / validation {r['split']['validation']} / test {r['split']['test']}.", "",
                  "| Model | Val RMSE (log) | Test MAE (USD) | Test RMSE (USD) | Test R² (USD) | Test MAE (log) | Test R² (log) |", "|---|---|---|---|---|---|---|"]
        lines.append(f"| Baseline: training median ({r['baseline_median']['value']}) | - | {b['mae_usd']} | {b['rmse_usd']} | {b['r2_usd']} | {b['mae_log']} | {b['r2_log']} |")
        for name, m in r["models"].items():
            x = m["test_fit_on_train_only"]
            lines.append(f"| {name} (fit on train only) | {m['validation']['rmse_log']} | {x['mae_usd']} | {x['rmse_usd']} | {x['r2_usd']} | {x['mae_log']} | {x['r2_log']} |")
        lines += ["", f"**Selected: {r['selected_model']}** ({r['selection_rule']}), refit on train+validation. Final test metrics: "
                  f"MAE {t['mae_usd']}, RMSE {t['rmse_usd']}, R² {t['r2_usd']} (USD scale); MAE {t['mae_log']}, R² {t['r2_log']} (log scale). "
                  f"Beats the median baseline on MAE: **{'yes' if r['beats_baseline_on_mae'] else 'no'}**.", "",
                  f"Prediction range: {r['interval']['method']}; empirical coverage on test = {r['interval']['empirical_coverage_on_test']} "
                  f"(nominal {r['interval']['nominal_coverage']}).", ""]
    lines += ["## Plain verdict", ""]
    for kind in KINDS:
        r = report["kinds"].get(kind)
        if r:
            t = r["final_test"]
            lines.append(f"* {kind}: R² {t['r2_usd']} on the USD scale and {t['r2_log']} on the log scale -> "
                         + ("LOW explanatory power; it beats the median baseline but most of the variation in budgets is not explained."
                            if (t["r2_usd"] or 0) < 0.4 else "moderate explanatory power."))
    lines += ["", "## How to read this", "",
              "* R² on the USD scale is dominated by a few large budgets; the log-scale numbers describe typical (relative) error better.",
              "* A low R² means the text/category/country features explain only part of what clients decide to pay. Treat estimates as a rough "
              "market reference, not a quote.", "* Descriptions were stripped of the price trailer and every money amount before featurizing "
              "(target-leakage control, covered by `tests/test_budget.py`).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=os.path.join(ROOT, "dataset", "upwork-jobs.csv"))
    parser.add_argument("--fast", action="store_true", help="smaller models (smoke test)")
    parser.add_argument("--limit", type=int, default=0, help="use only the first N CSV rows (smoke test)")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    started = time.time()
    frames = load_frames(args.csv)
    if args.limit:
        frames = {k: v.head(args.limit) for k, v in frames.items()}
    import pandas as pd
    rows_in_csv = sum(len(pd.read_csv(args.csv, usecols=["title"]).index) for _ in [0]) if not args.limit else args.limit
    report = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "source": os.path.basename(args.csv),
              "rows_in_csv": rows_in_csv, "seed": 42, "fast_mode": args.fast, "kinds": {}}
    for kind in KINDS:
        print(f"training {kind} ...", flush=True)
        pipeline, rep = train_kind(frames[kind], kind, fast=args.fast)
        report["kinds"][kind] = rep
        if not args.no_save:
            save_kind(pipeline, rep)
        print(f"  selected {rep['selected_model']}  test MAE {rep['final_test']['mae_usd']} R2 {rep['final_test']['r2_usd']} "
              f"(baseline MAE {rep['baseline_median']['test']['mae_usd']})", flush=True)
    report["seconds"] = round(time.time() - started, 1)
    if not args.no_save:
        os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
        with open(os.path.join(ROOT, "reports", "budget_model_evaluation.json"), "w") as f:
            json.dump(report, f, indent=2)
        with open(os.path.join(ROOT, "reports", "budget_model_evaluation.md"), "w") as f:
            f.write(render_markdown(report))
    print(f"done in {report['seconds']} s")


if __name__ == "__main__":
    main()
