"""OpenAgent Foundry Evaluation Package."""
__version__ = "0.1.0"

from eval.metrics import (
    field_f1,
    aggregate_field_f1,
    json_validity,
    verdict_accuracy,
    clause_metrics,
    compute_all_metrics,
    aggregate_metrics,
)

from eval.baselines import (
    Baseline,
    ZeroShotExtractor,
    FewShotExtractor,
    FineTunedExtractor,
    ZeroShotReviewer,
    RAGReviewer,
    create_baselines,
    build_few_shot_examples,
    load_rag_components,
)

from eval.runner import (
    run_evaluation,
    run_baseline_on_split,
    print_comparison_table,
    ExampleResult,
    BaselineResult,
)

__all__ = [
    # metrics
    "field_f1",
    "aggregate_field_f1",
    "json_validity",
    "verdict_accuracy",
    "clause_metrics",
    "compute_all_metrics",
    "aggregate_metrics",
    # baselines
    "Baseline",
    "ZeroShotExtractor",
    "FewShotExtractor",
    "FineTunedExtractor",
    "ZeroShotReviewer",
    "RAGReviewer",
    "create_baselines",
    "build_few_shot_examples",
    "load_rag_components",
    # runner
    "run_evaluation",
    "run_baseline_on_split",
    "print_comparison_table",
    "ExampleResult",
    "BaselineResult",
]