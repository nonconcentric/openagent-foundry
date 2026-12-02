data:
	python -m foundry.data.generate --seed 42 --out data/processed
test:
	python -m unittest discover -s tests -v
train:
	python training/train_qlora.py --config configs/train_qwen3b.yaml
