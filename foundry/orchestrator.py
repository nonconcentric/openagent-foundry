"""Orchestrator for multi-agent workflows (sequential, parallel, hybrid)."""
from __future__ import annotations
import time
from dataclasses import dataclass, field
from typing import Any
from enum import Enum
from collections import defaultdict

from foundry.schemas import Review

# Lazy imports to avoid circular dependency
def _get_agent_classes():
    from foundry.agents import (
        Agent, AgentRole, AgentMessage, AgentResult, create_agents,
        ExtractorAgent, CalculatorAgent, PolicyAgent, VerifierAgent
    )
    return Agent, AgentRole, AgentMessage, AgentResult, create_agents, ExtractorAgent, CalculatorAgent, PolicyAgent, VerifierAgent


class WorkflowMode(Enum):
    SEQUENTIAL = "sequential"
    PARALLEL = "parallel"
    HYBRID = "hybrid"


@dataclass
class WorkflowStep:
    """A step in the workflow dependency graph."""
    role: Any  # AgentRole
    dependencies: list = field(default_factory=list)
    parallel_group: str | None = None


@dataclass
class WorkflowResult:
    """Complete workflow execution result."""
    mode: WorkflowMode
    success: bool
    final_review: Review | None
    agent_results: dict
    total_latency_ms: float
    total_tokens_in: int
    total_tokens_out: int
    coordination_overhead_ms: float
    retry_counts: dict
    errors: list[str]


# Use string-based roles to avoid importing agents (which imports torch)
_ROLE_ORDER = ["extractor", "calculator", "policy", "verifier"]

# Dependency graph definitions (string-based)
_DEPENDENCY_GRAPHS = {
    "sequential": {
        "extractor": {"deps": [], "parallel_group": None},
        "calculator": {"deps": ["extractor"], "parallel_group": None},
        "policy": {"deps": ["extractor", "calculator"], "parallel_group": None},
        "verifier": {"deps": ["extractor", "calculator", "policy"], "parallel_group": None},
    },
    "parallel": {
        "extractor": {"deps": [], "parallel_group": None},
        "calculator": {"deps": ["extractor"], "parallel_group": "post_extract"},
        "policy": {"deps": ["extractor"], "parallel_group": "post_extract"},
        "verifier": {"deps": ["calculator", "policy"], "parallel_group": None},
    },
    "hybrid": {
        "extractor": {"deps": [], "parallel_group": None},
        "calculator": {"deps": ["extractor"], "parallel_group": "post_extract"},
        "policy": {"deps": ["extractor"], "parallel_group": "post_extract"},
        "verifier": {"deps": ["calculator", "policy"], "parallel_group": None},
    },
}


class DependencyGraph:
    """Manages agent dependency graph for workflow execution (string-based, no torch)."""

    def __init__(self, mode: WorkflowMode):
        self.mode = mode
        self._graph_def = _DEPENDENCY_GRAPHS[mode.value]

    def get_execution_order(self) -> list[list[str]]:
        """Return list of parallel groups (each group runs in parallel)."""
        if self.mode == WorkflowMode.SEQUENTIAL:
            return [["extractor"], ["calculator"], ["policy"], ["verifier"]]
        elif self.mode == WorkflowMode.PARALLEL:
            return [
                ["extractor"],
                ["calculator", "policy"],
                ["verifier"],
            ]
        else:  # HYBRID
            return [
                ["extractor"],
                ["calculator", "policy"],
                ["verifier"],
            ]

    def can_execute(self, role: str, completed: set) -> bool:
        """Check if agent's dependencies are satisfied."""
        deps = self._graph_def[role]["deps"]
        return all(dep in completed for dep in deps)

    def get_parallel_group(self, role: str) -> str | None:
        return self._graph_def[role]["parallel_group"]


class Orchestrator:
    """Orchestrates multi-agent workflows with retries, verification, and monitoring."""

    def __init__(
        self,
        mode: WorkflowMode = WorkflowMode.SEQUENTIAL,
        config: dict | None = None,
        device: str = "cuda",
        max_retries: int = 2,
        retry_delay: float = 0.5,
    ):
        self.mode = mode
        self.config = config or {}
        self.device = device
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.graph = DependencyGraph(mode)
        self._agents = None
        self._create_agents()

    def _create_agents(self):
        _, _, _, _, create_agents, _, _, _, _ = _get_agent_classes()
        self.agents = create_agents(self.config, self.device)

    def execute(
        self,
        invoice_text: str,
        ground_truth: Review | None = None,
    ) -> WorkflowResult:
        """Execute the full workflow on an invoice."""
        start_total = time.perf_counter()
        context = {"invoice_text": invoice_text}
        agent_results: dict = {}
        retry_counts: dict = defaultdict(int)
        errors: list[str] = []
        completed: set = set()

        for group in self.graph.get_execution_order():
            group_results = {}

            for role in group:
                agent = self.agents[role]
                result = self._execute_with_retry(agent, context, role)
                group_results[role] = result
                retry_counts[role] = getattr(result, 'retry_count', 0)

                if not result.success:
                    errors.append(f"{role}: {result.error}")

            for role, result in group_results.items():
                agent_results[role] = result
                if result.success and result.output:
                    self._update_context(context, role, result.output)
                    completed.add(role)
                else:
                    if role in ["extractor", "policy"]:
                        break

        final_review = self._build_final_review(context, agent_results)

        total_latency = (time.perf_counter() - start_total) * 1000
        coordination_overhead = self._compute_coordination_overhead(agent_results, total_latency)

        return WorkflowResult(
            mode=self.mode,
            success=all(r.success for r in agent_results.values()),
            final_review=final_review,
            agent_results=agent_results,
            total_latency_ms=total_latency,
            total_tokens_in=sum(getattr(r, 'tokens_in', 0) for r in agent_results.values()),
            total_tokens_out=sum(getattr(r, 'tokens_out', 0) for r in agent_results.values()),
            coordination_overhead_ms=coordination_overhead,
            retry_counts=dict(retry_counts),
            errors=errors,
        )

    def _execute_with_retry(self, agent: Any, context: dict, role: str) -> Any:
        """Execute agent with retry logic."""
        last_error = None
        for attempt in range(self.max_retries + 1):
            result = agent.execute(context, context)
            if result.success:
                result.retry_count = attempt
                return result
            last_error = result.error
            if attempt < self.max_retries:
                time.sleep(self.retry_delay)

        return AgentResult(
            role=role, success=False, output=None,
            error=f"Failed after {self.max_retries} retries: {last_error}",
            latency_ms=0, retry_count=self.max_retries
        )

    def _update_context(self, context: dict, role: str, output: dict):
        """Update shared context with agent output."""
        if role == "extractor":
            context["extracted_invoice"] = output
        elif role == "calculator":
            context["arithmetic_issues"] = output.get("arithmetic_issues", [])
        elif role == "policy":
            context["violations"] = output.get("violations", [])
            context["verdict"] = output.get("verdict", "")
        elif role == "verifier":
            context["verification"] = output

    def _build_final_review(self, context: dict, agent_results: dict) -> Review | None:
        """Construct final Review object from context."""
        extracted = context.get("extracted_invoice")
        if not extracted:
            return None

        from foundry.schemas import Invoice, Violation, ArithmeticIssue

        try:
            invoice = Invoice(**extracted)
            arithmetic_issues = [
                ArithmeticIssue(**i) for i in context.get("arithmetic_issues", [])
            ]
            violations = [
                Violation(**v) for v in context.get("violations", [])
            ]
            verdict = context.get("verdict", "reject")

            return Review(
                invoice=invoice,
                arithmetic_issues=arithmetic_issues,
                violations=violations,
                verdict=verdict,
            )
        except Exception:
            return None

    def _compute_coordination_overhead(
        self, agent_results: dict, total_latency: float
    ) -> float:
        """Compute coordination overhead = total - sum(agent latencies)."""
        agent_latencies = sum(getattr(r, 'latency_ms', 0) for r in agent_results.values())
        return max(0, total_latency - agent_latencies)


def run_workflow_comparison(
    config: dict,
    invoice_text: str,
    ground_truth: Review | None = None,
    device: str = "cuda",
) -> dict[WorkflowMode, WorkflowResult]:
    """Run all three workflow modes for comparison."""
    results = {}
    for mode in WorkflowMode:
        orchestrator = Orchestrator(mode=mode, config=config, device=device)
        results[mode] = orchestrator.execute(invoice_text, ground_truth)
    return results


def print_workflow_comparison(results: dict[WorkflowMode, WorkflowResult]):
    """Print comparison table for workflow modes."""
    print("\n" + "=" * 100)
    print("WORKFLOW MODE COMPARISON")
    print("=" * 100)
    header = f"{'Mode':<12} {'Success':<8} {'Latency(ms)':>12} {'Tokens In':>10} {'Tokens Out':>10} {'Overhead(ms)':>12} {'Retries':>8}"
    print(header)
    print("-" * len(header))

    for mode, r in results.items():
        total_retries = sum(r.retry_counts.values())
        print(f"{mode.value:<12} {str(r.success):<8} {r.total_latency_ms:>12.1f} {r.total_tokens_in:>10} {r.total_tokens_out:>10} {r.coordination_overhead_ms:>12.1f} {total_retries:>8}")

    print("\nPer-agent latencies:")
    for mode, r in results.items():
        print(f"  {mode.value}:")
        for role, ar in r.agent_results.items():
            print(f"    {role}: {ar.latency_ms:.1f}ms {'OK' if ar.success else 'FAIL'}" + (f" ({ar.error})" if not ar.success else ""))

    for mode, r in results.items():
        if r.final_review:
            print(f"\n  {mode.value} verdict: {r.final_review.verdict}")
            print(f"    violations: {[v.clause for v in r.final_review.violations]}")
            print(f"    arithmetic: {[a.check for a in r.final_review.arithmetic_issues]}")
            break