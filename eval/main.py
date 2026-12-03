#!/usr/bin/env python
"""Evaluation CLI for OpenAgent Foundry."""
from __future__ import annotations
import argparse
import yaml
from pathlib import Path

from eval.runner import (
    run_evaluation, print_comparison_table,
    run_workflow_evaluation, print_workflow_comparison_table,
)
from eval.stress import run_all_stress_tests, save_stress_results
from foundry.orchestrator import WorkflowMode


def load_config(config_path: str) -> dict:
    """Load YAML config."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run evaluation baselines and workflows")
    parser.add_argument("--config", default="configs/train_qwen3b.yaml", help="Config YAML path")
    parser.add_argument("--splits", nargs="+", default=["test_id", "test_ood"], help="Splits to evaluate")
    parser.add_argument("--baselines", nargs="+", default=None, help="Baselines to run (default: all)")
    parser.add_argument("--device", default="cuda", help="Device (cuda/cpu)")
    parser.add_argument("--output-dir", default="eval/results", help="Output directory")
    parser.add_argument("--adapter-path", default=None, help="Override adapter path")

    # Workflow evaluation
    parser.add_argument("--workflows", action="store_true", help="Run multi-agent workflow evaluation")
    parser.add_argument("--workflow-modes", nargs="+", default=None, help="Workflow modes (sequential, parallel, hybrid)")

    # Stress testing
    parser.add_argument("--stress", action="store_true", help="Run stress tests")
    parser.add_argument("--stress-output", default="eval/stress_results", help="Stress test output directory")

    args = parser.parse_args()

    config = load_config(args.config)
    if args.adapter_path:
        config["adapter_path"] = args.adapter_path

    print(f"Config: {config}")
    print(f"Splits: {args.splits}")
    print(f"Baselines: {args.baselines or 'all'}")
    print(f"Device: {args.device}")
    print(f"Output: {args.output_dir}")

    # Run baseline evaluation
    if not args.workflows and not args.stress:
        results = run_evaluation(
            config=config,
            splits=args.splits,
            baselines_to_run=args.baselines,
            device=args.device,
            output_dir=args.output_dir,
        )
        print_comparison_table(results)

    # Run workflow evaluation
    if args.workflows:
        mode_map = {"sequential": WorkflowMode.SEQUENTIAL, "parallel": WorkflowMode.PARALLEL, "hybrid": WorkflowMode.HYBRID}
        modes = [mode_map[m] for m in args.workflow_modes] if args.workflow_modes else list(WorkflowMode)

        workflow_results = run_workflow_evaluation(
            config=config,
            splits=args.splits,
            modes=modes,
            device=args.device,
            output_dir=args.output_dir,
        )
        print_workflow_comparison_table(workflow_results)

    # Run stress tests
    if args.stress:
        stress_results = run_all_stress_tests(config=config, device=args.device)
        save_stress_results(stress_results, args.stress_output)

    print(f"\nDetailed results saved to {args.output_dir}/")
    if args.stress:
        print(f"Stress results saved to {args.stress_output}/")


if __name__ == "__main__":
    main()