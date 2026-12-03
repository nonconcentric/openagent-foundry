# OpenAgent Foundry: Expense Compliance Specialist Agents

Fine-tuned open-weight extractor (QLoRA) + multi-agent compliance review (sequential / parallel / hybrid),
compared against zero-shot and prompted baselines on held-out and out-of-distribution invoices.

## Status
- [x] Phase 1: schemas, policy engine, calculator tool, synthetic data generator, splits, data card, tests
- [x] QLoRA training script + config (6GB GPU, Qwen2.5-1.5B for fast training)
- [x] Phase 2: baselines + eval harness (code complete)
- [x] Phase 3: fine-tuned model eval (code complete, needs adapter)
- [x] Phase 4: multi-agent workflows — sequential, parallel, hybrid (code complete)
- [x] Phase 5: stress tests — injection, malformed, OOD, conflicts (code complete)
- [ ] Phase 6: model card, report (needs training run + eval runs)

## Quickstart
    pip install -r requirements.txt
    python -m foundry.data.generate --seed 42 --out data/processed
    python -m unittest discover -s tests -v
    python training/train_qlora.py --config configs/train_qwen3b.yaml     # QLoRA (~10-15 min on RTX 3050 6GB)
    python -m eval.main --config configs/train_qwen3b.yaml --device cuda           # baselines
    python -m eval.main --config configs/train_qwen3b.yaml --device cuda --workflows  # multi-agent
    python -m eval.main --config configs/train_qwen3b.yaml --device cuda --stress     # stress tests
