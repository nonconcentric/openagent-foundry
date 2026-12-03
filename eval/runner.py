"""Evaluation runner: loads data, runs baselines, computes metrics."""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any
from dataclasses import dataclass, asdict

import torch
from foundry.policy import review
from foundry.schemas import Invoice
from foundry.orchestrator import Orchestrator, WorkflowMode, WorkflowResult

from eval.baselines import Baseline, create_baselines
from eval.metrics import compute_all_metrics, aggregate_metrics, json_validity


@dataclass
class ExampleResult:
    """Results for a single example."""
    example_id: str
    split: str
    baseline: str
    pred_invoice: dict | None
    pred_review: dict | None
    raw_output: str
    latency_ms: float
    json_valid: bool
    metrics: dict


@dataclass
class BaselineResult:
    """Aggregated results for a baseline on a split."""
    baseline: str
    split: str
    n_examples: int
    avg_latency_ms: float
    metrics: dict


def load_split(data_path: str, split: str) -> list[dict]:
    """Load a split from JSONL."""
    examples = []
    with open(f"{data_path}/{split}.jsonl") as f:
        for line in f:
            ex = json.loads(line)
            examples.append(ex)
    return examples


def run_baseline_on_split(
    baseline: Baseline,
    examples: list[dict],
    split: str,
    is_extractor: bool = True,
) -> list[ExampleResult]:
    """Run a baseline on all examples in a split."""
    results = []

    for ex in examples:
        invoice_text = ex["text"]
        gold_invoice = ex["invoice"]
        gold_review = {
            "arithmetic_issues": ex["arithmetic_issues"],
            "violations": ex["violations"],
            "verdict": ex["verdict"],
        }

        try:
            if is_extractor:
                pred_invoice, raw_output, latency = baseline.extract_invoice(invoice_text)
                pred_review = None
                if pred_invoice:
                    pred_review = review(pred_invoice)
            else:
                pred_review, raw_output, latency = baseline.run_full_review(invoice_text)
                pred_invoice = pred_review.get("invoice") if pred_review else None

            json_ok = json_validity(raw_output)

            metrics = compute_all_metrics(
                pred_review=pred_review or {"verdict": "", "violations": []},
                gold_review=gold_review,
                pred_invoice=pred_invoice,
                gold_invoice=gold_invoice,
            )
            metrics["json_valid"] = json_ok

            results.append(ExampleResult(
                example_id=ex["id"],
                split=split,
                baseline=baseline.name,
                pred_invoice=pred_invoice,
                pred_review=pred_review,
                raw_output=raw_output,
                latency_ms=latency,
                json_valid=json_ok,
                metrics=metrics,
            ))
        except Exception as e:
            print(f"Error on {ex['id']} with {baseline.name}: {e}")
            results.append(ExampleResult(
                example_id=ex["id"],
                split=split,
                baseline=baseline.name,
                pred_invoice=None,
                pred_review=None,
                raw_output=f"ERROR: {e}",
                latency_ms=0.0,
                json_valid=False,
                metrics={},
            ))

    return results


def run_evaluation(
    config: dict,
    splits: list[str] = None,
    baselines_to_run: list[str] = None,
    device: str = "cuda",
    output_dir: str = "eval/results",
) -> dict[str, BaselineResult]:
    """Run full evaluation across splits and baselines."""
    if splits is None:
        splits = ["test_id", "test_ood"]
    if baselines_to_run is None:
        baselines_to_run = ["zero_shot", "few_shot", "fine_tuned", "zero_shot_reviewer", "rag_reviewer"]

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    all_baselines = create_baselines(config, device)
    baselines = {k: v for k, v in all_baselines.items() if k in baselines_to_run}

    data_dir = config.get("data_dir", "data/processed")
    all_results = {}

    for split in splits:
        print(f"\n=== Loading {split} ===")
        examples = load_split(data_dir, split)
        print(f"Loaded {len(examples)} examples")

        for name, baseline in baselines.items():
            is_extractor = name in ["zero_shot", "few_shot", "fine_tuned"]
            print(f"Running {name} on {split}...")

            start = time.perf_counter()
            results = run_baseline_on_split(baseline, examples, split, is_extractor)
            elapsed = time.perf_counter() - start

            # Aggregate
            valid_results = [r for r in results if r.metrics]
            agg = aggregate_metrics([r.metrics for r in valid_results]) if valid_results else {}
            agg["avg_latency_ms"] = sum(r.latency_ms for r in results) / len(results) if results else 0

            baseline_result = BaselineResult(
                baseline=name,
                split=split,
                n_examples=len(examples),
                avg_latency_ms=agg.get("avg_latency_ms", 0),
                metrics=agg,
            )
            all_results[f"{name}_{split}"] = baseline_result

            # Save per-example results
            out_file = Path(output_dir) / f"{name}_{split}_details.jsonl"
            with open(out_file, "w") as f:
                for r in results:
                    f.write(json.dumps({
                        "example_id": r.example_id,
                        "baseline": r.baseline,
                        "split": r.split,
                        "latency_ms": r.latency_ms,
                        "json_valid": r.json_valid,
                        "pred_invoice": r.pred_invoice,
                        "pred_review": r.pred_review,
                        "raw_output": r.raw_output[:500] if r.raw_output else "",
                        "metrics": r.metrics,
                    }, ensure_ascii=False) + "\n")

            print(f"  {name}: verdict_acc={agg.get('verdict_accuracy', 0):.3f}, "
                  f"ext_f1={agg.get('extraction', {}).get('macro_f1', 0):.3f}, "
                  f"json_valid={agg.get('json_validity_rate', 0):.3f}, "
                  f"latency={agg.get('avg_latency_ms', 0):.1f}ms")

    # Save summary
    summary = {k: asdict(v) for k, v in all_results.items()}
    with open(Path(output_dir) / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return all_results


@dataclass
class WorkflowEvalResult:
    """Results for a workflow mode on a split."""
    mode: str
    split: str
    n_examples: int
    avg_latency_ms: float
    metrics: dict
    coordination_overhead_ms: float
    total_tokens_in: int
    total_tokens_out: int


def run_workflow_on_split(
    orchestrator: Orchestrator,
    examples: list[dict],
    split: str,
) -> list[ExampleResult]:
    """Run a multi-agent workflow on all examples in a split."""
    results = []

    for ex in examples:
        invoice_text = ex["text"]
        gold_invoice = ex["invoice"]
        gold_review = {
            "arithmetic_issues": ex["arithmetic_issues"],
            "violations": ex["violations"],
            "verdict": ex["verdict"],
        }

        try:
            workflow_result = orchestrator.execute(invoice_text)

            pred_invoice = None
            pred_review = None
            if workflow_result.final_review:
                pred_invoice = workflow_result.final_review.invoice.model_dump()
                pred_review = {
                    "verdict": workflow_result.final_review.verdict,
                    "violations": [{"clause": v.clause, "detail": v.detail} for v in workflow_result.final_review.violations],
                    "arithmetic_issues": [{"check": a.check, "detail": a.detail} for a in workflow_result.final_review.arithmetic_issues],
                }

            # For workflows, we don't have a single raw_output, so use verdict
            raw_output = f"verdict: {pred_review['verdict'] if pred_review else 'none'}"
            json_ok = pred_review is not None

            metrics = compute_all_metrics(
                pred_review=pred_review or {"verdict": "", "violations": []},
                gold_review=gold_review,
                pred_invoice=pred_invoice,
                gold_invoice=gold_invoice,
            )
            metrics["json_valid"] = json_ok

            results.append(ExampleResult(
                example_id=ex["id"],
                split=split,
                baseline=f"workflow_{orchestrator.mode.value}",
                pred_invoice=pred_invoice,
                pred_review=pred_review,
                raw_output=raw_output,
                latency_ms=workflow_result.total_latency_ms,
                json_valid=json_ok,
                metrics=metrics,
            ))
        except Exception as e:
            print(f"Error on {ex['id']} with workflow_{orchestrator.mode.value}: {e}")
            results.append(ExampleResult(
                example_id=ex["id"],
                split=split,
                baseline=f"workflow_{orchestrator.mode.value}",
                pred_invoice=None,
                pred_review=None,
                raw_output=f"ERROR: {e}",
                latency_ms=0.0,
                json_valid=False,
                metrics={},
            ))

    return results


def run_workflow_evaluation(
    config: dict,
    splits: list[str] = None,
    modes: list[WorkflowMode] = None,
    device: str = "cuda",
    output_dir: str = "eval/results",
) -> dict[str, WorkflowEvalResult]:
    """Run multi-agent workflow evaluation across splits and modes."""
    if splits is None:
        splits = ["test_id", "test_ood"]
    if modes is None:
        modes = [WorkflowMode.SEQUENTIAL, WorkflowMode.PARALLEL, WorkflowMode.HYBRID]

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    data_dir = config.get("data_dir", "data/processed")
    all_results = {}

    for split in splits:
        print(f"\n=== Loading {split} for workflows ===")
        examples = load_split(data_dir, split)
        print(f"Loaded {len(examples)} examples")

        for mode in modes:
            print(f"Running {mode.value} workflow on {split}...")
            orchestrator = Orchestrator(mode=mode, config=config, device=device)

            start = time.perf_counter()
            results = run_workflow_on_split(orchestrator, examples, split)
            elapsed = time.perf_counter() - start

            # Aggregate
            valid_results = [r for r in results if r.metrics]
            agg = aggregate_metrics([r.metrics for r in valid_results]) if valid_results else {}

            # Compute avg coordination overhead
            avg_overhead = sum(
                r.metrics.get("coordination_overhead_ms", 0) for r in valid_results
            ) / len(valid_results) if valid_results else 0

            # Get total tokens from last workflow result (approximate)
            total_tokens_in = sum(r.tokens_in for r in orchestrator.agents.values()) if hasattr(orchestrator, 'agents') else 0

            workflow_result = WorkflowEvalResult(
                mode=mode.value,
                split=split,
                n_examples=len(examples),
                avg_latency_ms=agg.get("avg_latency_ms", 0),
                metrics=agg,
                coordination_overhead_ms=avg_overhead,
                total_tokens_in=0,  # Would need to track per-example
                total_tokens_out=0,
            )
            all_results[f"workflow_{mode.value}_{split}"] = workflow_result

            # Save per-example results
            out_file = Path(output_dir) / f"workflow_{mode.value}_{split}_details.jsonl"
            with open(out_file, "w") as f:
                for r in results:
                    f.write(json.dumps({
                        "example_id": r.example_id,
                        "baseline": r.baseline,
                        "split": r.split,
                        "latency_ms": r.latency_ms,
                        "json_valid": r.json_valid,
                        "pred_invoice": r.pred_invoice,
                        "pred_review": r.pred_review,
                        "raw_output": r.raw_output[:500] if r.raw_output else "",
                        "metrics": r.metrics,
                    }, ensure_ascii=False) + "\n")

            print(f"  workflow_{mode.value}: verdict_acc={agg.get('verdict_accuracy', 0):.3f}, "
                  f"ext_f1={agg.get('extraction', {}).get('macro_f1', 0):.3f}, "
                  f"json_valid={agg.get('json_validity_rate', 0):.3f}, "
                  f"latency={agg.get('avg_latency_ms', 0):.1f}ms")

    # Save summary
    summary = {k: asdict(v) for k, v in all_results.items()}
    with open(Path(output_dir) / "workflow_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return all_results


def print_workflow_comparison_table(results: dict[str, WorkflowEvalResult]):
    """Print workflow comparison table."""
    print("\n" + "=" * 100)
    print("MULTI-AGENT WORKFLOW COMPARISON")
    print("=" * 100)

    splits = ["test_id", "test_ood"]
    modes = ["sequential", "parallel", "hybrid"]

    header = f"{'Mode':<12} {'Split':<10} {'Verdict Acc':>12} {'Ext F1':>10} {'JSON Valid':>12} {'Latency(ms)':>12} {'Overhead(ms)':>12}"
    print(header)
    print("-" * len(header))

    for split in splits:
        for mode in modes:
            key = f"workflow_{mode}_{split}"
            if key in results:
                r = results[key]
                m = r.metrics
                print(f"{mode:<12} {split:<10} "
                      f"{m.get('verdict_accuracy', 0):>12.3f} "
                      f"{m.get('extraction', {}).get('macro_f1', 0):>10.3f} "
                      f"{m.get('json_validity_rate', 0):>12.3f} "
                      f"{r.avg_latency_ms:>12.1f} "
                      f"{r.coordination_overhead_ms:>12.1f}")
        print()


def print_comparison_table(results: dict[str, BaselineResult]):
    """Print a nice comparison table."""
    print("\n" + "=" * 100)
    print("EVALUATION SUMMARY")
    print("=" * 100)

    splits = ["test_id", "test_ood"]
    baselines = ["zero_shot", "few_shot", "fine_tuned", "zero_shot_reviewer", "rag_reviewer"]

    header = f"{'Baseline':<25} {'Split':<10} {'Verdict Acc':>12} {'Ext F1':>10} {'JSON Valid':>12} {'Latency(ms)':>12}"
    print(header)
    print("-" * len(header))

    for split in splits:
        for bl in baselines:
            key = f"{bl}_{split}"
            if key in results:
                r = results[key]
                m = r.metrics
                print(f"{bl:<25} {split:<10} "
                      f"{m.get('verdict_accuracy', 0):>12.3f} "
                      f"{m.get('extraction', {}).get('macro_f1', 0):>10.3f} "
                      f"{m.get('json_validity_rate', 0):>12.3f} "
                      f"{r.avg_latency_ms:>12.1f}")
        print()

    # Per-clause breakdown for best extractor on test_id
    best_key = "fine_tuned_test_id" if "fine_tuned_test_id" in results else "zero_shot_test_id"
    if best_key in results:
        print(f"\nPer-clause F1 ({best_key}):")
        clauses = results[best_key].metrics.get("clauses", {})
        for clause, m in sorted(clauses.items()):
            print(f"  {clause}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} (support={m['support']})")