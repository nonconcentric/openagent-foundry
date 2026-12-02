# OpenAgent Foundry: Expense Compliance Specialist Agents

Fine-tuned open-weight extractor (QLoRA) + multi-agent compliance review (sequential / parallel / hybrid),
compared against zero-shot and prompted baselines on held-out and out-of-distribution invoices.

## Status
- [x] Phase 1: schemas, policy engine, calculator tool, synthetic data generator, splits, data card, tests
- [x] QLoRA training script + config (6GB GPU)
- [ ] Phase 2: baselines + eval harness
- [ ] Phase 3: fine-tuned model eval
- [ ] Phase 4: multi-agent workflows
- [ ] Phase 5: stress tests
- [ ] Phase 6: model card, report

## Quickstart
    pip install -r requirements.txt
    make data      # regenerate dataset (deterministic, seed 42)
    make test
    make train     # QLoRA on the Extractor (needs CUDA GPU)
