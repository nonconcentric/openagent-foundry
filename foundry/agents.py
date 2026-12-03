"""Multi-agent system for expense compliance review."""
from __future__ import annotations
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from enum import Enum

from foundry.schemas import Invoice, Review, Violation, ArithmeticIssue
from foundry.policy import review as policy_review, evaluate_policy, verdict_from
from foundry.calculator import check_arithmetic
from eval.baselines import Baseline, FineTunedExtractor, ZeroShotExtractor


class AgentRole(Enum):
    EXTRACTOR = "extractor"
    CALCULATOR = "calculator"
    POLICY = "policy"
    VERIFIER = "verifier"


@dataclass
class AgentMessage:
    """Structured message between agents."""
    sender: AgentRole
    recipient: AgentRole
    payload: dict
    timestamp: float = field(default_factory=time.time)
    retry_count: int = 0


@dataclass
class AgentResult:
    """Result from an agent execution."""
    role: AgentRole
    success: bool
    output: dict | None
    error: str | None = None
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


class Agent(ABC):
    """Base agent class."""

    def __init__(self, role: AgentRole, name: str):
        self.role = role
        self.name = name

    @abstractmethod
    def execute(self, input_data: dict, context: dict) -> AgentResult:
        """Execute agent logic."""
        pass

    def validate_output(self, output: dict) -> tuple[bool, str | None]:
        """Validate agent output against schema."""
        return True, None


class ExtractorAgent(Agent):
    """Extracts structured invoice JSON from raw text."""

    def __init__(self, baseline: Baseline):
        super().__init__(AgentRole.EXTRACTOR, "InvoiceExtractor")
        self.baseline = baseline

    def execute(self, input_data: dict, context: dict) -> AgentResult:
        start = time.perf_counter()
        invoice_text = input_data.get("invoice_text", "")

        try:
            pred_invoice, raw_output, latency = self.baseline.extract_invoice(invoice_text)
            tokens_in = len(self.baseline.tokenizer.encode(invoice_text)) if self.baseline.tokenizer else 0
            tokens_out = len(self.baseline.tokenizer.encode(raw_output)) if self.baseline.tokenizer else 0

            if pred_invoice is None:
                return AgentResult(
                    role=self.role, success=False, output=None,
                    error="Failed to parse extraction JSON", latency_ms=latency,
                    tokens_in=tokens_in, tokens_out=tokens_out
                )

            # Validate against Invoice schema
            try:
                Invoice(**pred_invoice)
            except Exception as e:
                return AgentResult(
                    role=self.role, success=False, output=None,
                    error=f"Schema validation failed: {e}", latency_ms=latency,
                    tokens_in=tokens_in, tokens_out=tokens_out
                )

            return AgentResult(
                role=self.role, success=True, output=pred_invoice,
                latency_ms=latency, tokens_in=tokens_in, tokens_out=tokens_out
            )
        except Exception as e:
            return AgentResult(
                role=self.role, success=False, output=None,
                error=str(e), latency_ms=(time.perf_counter() - start) * 1000
            )


class CalculatorAgent(Agent):
    """Deterministic arithmetic verification (no LLM)."""

    def __init__(self):
        super().__init__(AgentRole.CALCULATOR, "ArithmeticCalculator")

    def execute(self, input_data: dict, context: dict) -> AgentResult:
        start = time.perf_counter()
        invoice = input_data.get("invoice") or context.get("extracted_invoice")

        if not invoice:
            return AgentResult(
                role=self.role, success=False, output=None,
                error="No invoice data provided"
            )

        try:
            issues = check_arithmetic(invoice)
            return AgentResult(
                role=self.role, success=True, output={"arithmetic_issues": issues},
                latency_ms=(time.perf_counter() - start) * 1000
            )
        except Exception as e:
            return AgentResult(
                role=self.role, success=False, output=None,
                error=str(e), latency_ms=(time.perf_counter() - start) * 1000
            )


class PolicyAgent(Agent):
    """Policy compliance checking (deterministic engine)."""

    def __init__(self):
        super().__init__(AgentRole.POLICY, "PolicyEngine")

    def execute(self, input_data: dict, context: dict) -> AgentResult:
        start = time.perf_counter()
        invoice = input_data.get("invoice") or context.get("extracted_invoice")
        arithmetic_issues = input_data.get("arithmetic_issues") or context.get("arithmetic_issues")

        if not invoice:
            return AgentResult(
                role=self.role, success=False, output=None,
                error="No invoice data provided"
            )

        try:
            violations = evaluate_policy(invoice, arithmetic_issues)
            verdict = verdict_from(violations)
            return AgentResult(
                role=self.role, success=True,
                output={"violations": violations, "verdict": verdict},
                latency_ms=(time.perf_counter() - start) * 1000
            )
        except Exception as e:
            return AgentResult(
                role=self.role, success=False, output=None,
                error=str(e), latency_ms=(time.perf_counter() - start) * 1000
            )


class VerifierAgent(Agent):
    """Verifies consistency between extraction and policy results."""

    def __init__(self):
        super().__init__(AgentRole.VERIFIER, "ConsistencyVerifier")

    def execute(self, input_data: dict, context: dict) -> AgentResult:
        start = time.perf_counter()
        extracted = context.get("extracted_invoice")
        arithmetic = context.get("arithmetic_issues", [])
        violations = context.get("violations", [])
        verdict = context.get("verdict", "")

        if not extracted:
            return AgentResult(
                role=self.role, success=False, output=None,
                error="No extracted invoice to verify"
            )

        try:
            # Re-run policy review on extracted invoice for consistency check
            review_result = policy_review(extracted)

            # Check consistency
            mismatches = []
            if review_result["verdict"] != verdict:
                mismatches.append(f"Verdict mismatch: policy_review={review_result['verdict']} vs pipeline={verdict}")

            # Check violation clauses match
            review_clauses = {v["clause"] for v in review_result["violations"]}
            pipeline_clauses = {v["clause"] for v in violations}
            if review_clauses != pipeline_clauses:
                mismatches.append(f"Clause mismatch: review={review_clauses} vs pipeline={pipeline_clauses}")

            # Check arithmetic issues match
            review_arith = {i["check"] for i in review_result["arithmetic_issues"]}
            pipeline_arith = {i["check"] for i in arithmetic}
            if review_arith != pipeline_arith:
                mismatches.append(f"Arithmetic mismatch: review={review_arith} vs pipeline={pipeline_arith}")

            verified = len(mismatches) == 0

            return AgentResult(
                role=self.role, success=verified,
                output={
                    "verified": verified,
                    "mismatches": mismatches,
                    "review_result": review_result,
                },
                latency_ms=(time.perf_counter() - start) * 1000
            )
        except Exception as e:
            return AgentResult(
                role=self.role, success=False, output=None,
                error=str(e), latency_ms=(time.perf_counter() - start) * 1000
            )


def create_agents(config: dict, device: str = "cuda") -> dict[AgentRole, Agent]:
    """Factory to create all agents."""
    from eval.baselines import create_baselines

    baselines = create_baselines(config, device)

    # Use fine-tuned if available, else zero-shot
    extractor_baseline = baselines.get("fine_tuned") or baselines.get("zero_shot")

    return {
        AgentRole.EXTRACTOR: ExtractorAgent(extractor_baseline),
        AgentRole.CALCULATOR: CalculatorAgent(),
        AgentRole.POLICY: PolicyAgent(),
        AgentRole.VERIFIER: VerifierAgent(),
    }