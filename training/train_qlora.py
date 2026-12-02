"""QLoRA fine-tuning of the Extractor specialist. Plain transformers Trainer + peft (no TRL), so it is
robust to library version changes. Loss is computed on the assistant (JSON) tokens only.
Usage:  python training/train_qlora.py --config configs/train_qwen3b.yaml
"""
import argparse, json, time
from pathlib import Path

import torch, yaml
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer,
                          TrainingArguments, set_seed)


class SFTSet(Dataset):
    def __init__(self, path, tok, max_len):
        self.items, skipped = [], 0
        for line in open(path):
            msgs = json.loads(line)["messages"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(msgs[-1]["content"] + tok.eos_token, add_special_tokens=False)["input_ids"]
            if len(p_ids) + len(a_ids) > max_len:
                skipped += 1; continue
            self.items.append({"input_ids": p_ids + a_ids, "labels": [-100] * len(p_ids) + a_ids})
        print(f"{path}: {len(self.items)} examples ({skipped} skipped for length)")

    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id); lab = torch.full((len(batch), n), -100); att = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        L = len(b["input_ids"])
        ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
    return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", required=True); a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config)); set_seed(cfg["seed"])
    tok = AutoTokenizer.from_pretrained(cfg["model"]); tok.pad_token = tok.pad_token or tok.eos_token
    q = cfg["quant"]
    bnb = BitsAndBytesConfig(load_in_4bit=q["load_in_4bit"], bnb_4bit_quant_type=q["quant_type"],
                             bnb_4bit_use_double_quant=q["double_quant"], bnb_4bit_compute_dtype=getattr(torch, q["compute_dtype"]))
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], quantization_config=bnb, device_map={"": 0},
                                                 torch_dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    l = cfg["lora"]
    model = get_peft_model(model, LoraConfig(r=l["r"], lora_alpha=l["alpha"], lora_dropout=l["dropout"],
                                             target_modules=l["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    train, val = SFTSet(cfg["train_file"], tok, cfg["max_len"]), SFTSet(cfg["val_file"], tok, cfg["max_len"])
    out = Path(cfg["output_dir"]); out.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(output_dir=str(out), num_train_epochs=cfg["epochs"], per_device_train_batch_size=cfg["batch_size"],
                             per_device_eval_batch_size=1, gradient_accumulation_steps=cfg["grad_accum"], learning_rate=cfg["lr"],
                             warmup_ratio=cfg["warmup_ratio"], lr_scheduler_type="cosine", bf16=True, logging_steps=10,
                             eval_strategy="epoch", save_strategy="epoch", save_total_limit=2, optim="paged_adamw_8bit",
                             gradient_checkpointing=True, report_to="none", seed=cfg["seed"], remove_unused_columns=False)
    trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    t0 = time.time(); trainer.train(); secs = time.time() - t0
    model.save_pretrained(out / "adapter"); tok.save_pretrained(out / "adapter")
    stats = {"train_seconds": round(secs, 1), "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
             "gpu": torch.cuda.get_device_name(0), "config": cfg}
    json.dump(stats, open(out / "train_stats.json", "w"), indent=2)
    print("DONE", stats["train_seconds"], "s, peak VRAM", stats["peak_vram_gb"], "GB")


if __name__ == "__main__":
    main()
