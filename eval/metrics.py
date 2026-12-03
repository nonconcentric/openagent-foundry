"""Evaluation metrics for invoice extraction and compliance verdicts."""
from __future__ import annotations
import json
from typing import Any
from collections import Counter
from foundry.schemas import Invoice, Review, Violation, ArithmeticIssue


def safe_json_parse(text: str) -> dict | None:
    """Try to parse JSON from model output; return dict or None."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def invoice_to_flat_dict(inv: dict) -> dict[str, Any]:
    """Flatten Invoice dict for field-level comparison."""
    flat = {}
    for k, v in inv.items():
        if k == "line_items":
            for i, item in enumerate(v):
                for fk, fv in item.items():
                    flat[f"line_items[{i}].{fk}"] = fv
        elif k == "nights" and v is None:
            flat[k] = None
        else:
            flat[k] = v
    return flat


def field_f1(pred: dict, gold: dict) -> dict[str, float]:
    """Compute per-field precision, recall, F1 for flat dicts."""
    pred_flat = invoice_to_flat_dict(pred)
    gold_flat = invoice_to_flat_dict(gold)

    all_keys = set(pred_flat.keys()) | set(gold_flat.keys())
    results = {}

    for k in all_keys:
        p_val = pred_flat.get(k)
        g_val = gold_flat.get(k)

        if p_val is None and g_val is None:
            results[k] = {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        elif p_val is None or g_val is None:
            results[k] = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        else:
            # For numeric fields, allow small tolerance
            if isinstance(p_val, (int, float)) and isinstance(g_val, (int, float)):
                match = abs(p_val - g_val) < 0.02
            else:
                match = str(p_val).strip().lower() == str(g_val).strip().lower()

            if match:
                results[k] = {"precision": 1.0, "recall": 1.0, "f1": 1.0}
            else:
                results[k] = {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    return results


def aggregate_field_f1(per_field: dict[str, dict]) -> dict[str, float]:
    """Aggregate per-field F1 into macro averages."""
    if not per_field:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    n = len(per_field)
    return {
        "precision": sum(v["precision"] for v in per_field.values()) / n,
        "recall": sum(v["recall"] for v in per_field.values()) / n,
        "f1": sum(v["f1"] for v in per_field.values()) / n,
    }


def json_validity(pred_text: str) -> bool:
    """Check if model output is valid JSON matching Invoice schema."""
    parsed = safe_json_parse(pred_text)
    if parsed is None:
        return False
    try:
        Invoice(**parsed)
        return True
    except Exception:
        return False


def verdict_accuracy(pred_verdict: str, gold_verdict: str) -> dict[str, float]:
    """Compute verdict-level metrics."""
    labels = ["approve", "flag", "reject"]
    correct = pred_verdict == gold_verdict
    return {
        "accuracy": 1.0 if correct else 0.0,
        "per_class": {lbl: 1.0 if (pred_verdict == lbl and gold_verdict == lbl) else 0.0 for lbl in labels},
    }


def clause_metrics(pred_violations: list[dict], gold_violations: list[dict]) -> dict[str, dict]:
    """Per-clause precision, recall, F1."""
    pred_clauses = {v["clause"] for v in pred_violations}
    gold_clauses = {v["clause"] for v in gold_violations}
    all_clauses = pred_clauses | gold_clauses

    results = {}
    for clause in all_clauses:
        tp = 1 if clause in pred_clauses and clause in gold_clauses else 0
        fp = 1 if clause in pred_clauses and clause not in gold_clauses else 0
        fn = 1 if clause not in pred_clauses and clause in gold_clauses else 0

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        results[clause] = {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
    return results


def compute_all_metrics(pred_review: dict, gold_review: dict, pred_invoice: dict | None, gold_invoice: dict) -> dict:
    """Compute full metric suite for one example."""
    metrics = {}

    # Extraction metrics (only if we have a predicted invoice)
    if pred_invoice is not None:
        per_field = field_f1(pred_invoice, gold_invoice)
        metrics["extraction"] = {
            "per_field": per_field,
            "macro": aggregate_field_f1(per_field),
        }
    else:
        metrics["extraction"] = {"per_field": {}, "macro": {"precision": 0.0, "recall": 0.0, "f1": 0.0}}

    # JSON validity
    metrics["json_valid"] = False  # Set by caller based on raw output

    # Verdict metrics
    metrics["verdict"] = verdict_accuracy(pred_review.get("verdict", ""), gold_review.get("verdict", ""))

    # Clause metrics
    metrics["clauses"] = clause_metrics(pred_review.get("violations", []), gold_review.get("violations", []))

    return metrics


def aggregate_metrics(all_metrics: list[dict]) -> dict:
    """Aggregate metrics across a dataset."""
    if not all_metrics:
        return {}

    n = len(all_metrics)

    # Extraction macro averages
    ext_prec = sum(m["extraction"]["macro"]["precision"] for m in all_metrics) / n
    ext_rec = sum(m["extraction"]["macro"]["recall"] for m in all_metrics) / n
    ext_f1 = sum(m["extraction"]["macro"]["f1"] for m in all_metrics) / n

    # JSON validity rate
    json_valid_rate = sum(1 for m in all_metrics if m.get("json_valid", False)) / n

    # Verdict accuracy
    verdict_acc = sum(m["verdict"]["accuracy"] for m in all_metrics) / n

    # Per-verdict-class accuracy
    verdict_classes = ["approve", "flag", "reject"]
    verdict_per_class = {}
    for cls in verdict_classes:
        cls_correct = sum(1 for m in all_metrics if m["verdict"]["per_class"].get(cls, 0) == 1.0)
        cls_total = sum(1 for m in all_metrics if m["verdict"]["per_class"].get(cls, 0) in (0.0, 1.0))
        verdict_per_class[cls] = cls_correct / cls_total if cls_total > 0 else 0.0

    # Clause metrics (macro across examples)
    all_clauses = set()
    for m in all_metrics:
        all_clauses.update(m["clauses"].keys())

    clause_agg = {}
    for clause in sorted(all_clauses):
        tp = sum(m["clauses"].get(clause, {}).get("tp", 0) for m in all_metrics)
        fp = sum(m["clauses"].get(clause, {}).get("fp", 0) for m in all_metrics)
        fn = sum(m["clauses"].get(clause, {}).get("fn", 0) for m in all_metrics)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        clause_agg[clause] = {"precision": prec, "recall": rec, "f1": f1, "support": tp + fn}

    return {
        "n_examples": n,
        "extraction": {"macro_precision": ext_prec, "macro_recall": ext_rec, "macro_f1": ext_f1},
        "json_validity_rate": json_valid_rate,
        "verdict_accuracy": verdict_acc,
        "verdict_per_class": verdict_per_class,
        "clauses": clause_agg,
    }