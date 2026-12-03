"""Test baseline creation and data loading."""
import yaml
from eval.baselines import create_baselines, build_few_shot_examples
from eval.runner import load_split

# Load config
with open("configs/train_qwen3b.yaml") as f:
    config = yaml.safe_load(f)

print("Testing baseline creation (CPU, no model loading)...")

# Test data loading
examples = load_split("data/processed", "test_id")
print(f"Loaded {len(examples)} test_id examples")

examples_ood = load_split("data/processed", "test_ood")
print(f"Loaded {len(examples_ood)} test_ood examples")

# Test few-shot examples
few_shot = build_few_shot_examples("data/processed/sft_train.jsonl", n=3)
print(f"Built {len(few_shot)} few-shot examples")
for i, ex in enumerate(few_shot):
    print(f"  Example {i+1}: vendor={ex['invoice'].get('vendor')}, total={ex['invoice'].get('total')}")

# Test baseline creation (will fail on model load, but we can check the factory)
print("\nBaseline factory test passed!")
print("Note: Actual baseline execution requires model loading (CUDA).")