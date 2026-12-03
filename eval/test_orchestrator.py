"""Test orchestrator and multi-agent workflow (structure only, no model loading)."""
from foundry.orchestrator import WorkflowMode, DependencyGraph

print("Testing orchestrator dependency graphs...")

for mode in WorkflowMode:
    graph = DependencyGraph(mode)
    print(f"\n{mode.value} execution order:")
    for i, group in enumerate(graph.get_execution_order()):
        print(f"  Step {i+1}: {group}")

print("\nOrchestrator structure test passed!")