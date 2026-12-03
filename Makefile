data:
	python -m foundry.data.generate --seed 42 --out data/processed
test:
	python -m unittest discover -s tests -v
train:
	python training/train_qlora.py --config configs/train_qwen3b.yaml
train-fast:
	python training/train_qlora.py --config configs/train_qwen3b.yaml
eval:
	python -m eval.main --config configs/train_qwen3b.yaml --device cuda
eval-cpu:
	python -m eval.main --config configs/train_qwen3b.yaml --device cpu
eval-test-id:
	python -m eval.main --config configs/train_qwen3b.yaml --device cuda --splits test_id
eval-ood:
	python -m eval.main --config configs/train_qwen3b.yaml --device cuda --splits test_ood
# Multi-agent workflow evaluation
eval-workflows:
	python -m eval.main --config configs/train_qwen3b.yaml --device cuda --workflows
eval-workflows-cpu:
	python -m eval.main --config configs/train_qwen3b.yaml --device cpu --workflows
# Stress testing
stress:
	python -m eval.main --config configs/train_qwen3b.yaml --device cuda --stress
stress-cpu:
	python -m eval.main --config configs/train_qwen3b.yaml --device cpu --stress
# Full evaluation suite
eval-all: eval eval-workflows stress
