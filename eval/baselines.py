"""Baseline model runners for evaluation."""
from __future__ import annotations
import json
import time
from abc import ABC, abstractmethod
from typing import Any
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from foundry.policy import review
from foundry.schemas import Invoice
from eval.metrics import safe_json_parse, json_validity


SYSTEM_PROMPT = (
    "You are an invoice extraction engine. Read the document and output ONLY a JSON object "
    "with the fields: vendor, invoice_no, invoice_date, submission_date, employee, department, category, "
    "currency, nights, line_items[{description, qty, unit_price, amount}], subtotal, tax_rate, tax, total, "
    "approval_by, approval_level. Dates are ISO YYYY-MM-DD. Use null for absent values."
)

REVIEW_PROMPT = (
    "You are an expense compliance reviewer. Read the invoice document and output ONLY a JSON object "
    "with the fields: invoice (the extracted invoice), arithmetic_issues (list of {check, detail}), "
    "violations (list of {clause, detail}), verdict (approve/flag/reject). "
    "Use the company policy: required fields (P-01), category limits (P-02), lodging cap $250/night (P-03), "
    "economy airfare only (P-04), no alcohol (P-05), >$1000 needs Director/VP (P-06), >$5000 needs VP (P-07), "
    "submit within 60 days (P-08), gifts >$100 rejected (P-09), arithmetic integrity ±$0.01 (P-10)."
)


class Baseline(ABC):
    """Abstract baseline runner."""

    def __init__(self, name: str, model_path: str, adapter_path: str | None = None, device: str = "cuda"):
        self.name = name
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.device = device
        self.model = None
        self.tokenizer = None

    def load(self):
        """Load model and tokenizer."""
        if self.model is not None:
            return

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
            device_map={"": self.device},
            trust_remote_code=True,
        )

        if self.adapter_path:
            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            self.model = self.model.merge_and_unload()  # merge for faster inference

        self.model.eval()

    @abstractmethod
    def build_prompt(self, invoice_text: str) -> str:
        """Build the prompt for this baseline."""
        pass

    def generate(self, prompt: str, max_new_tokens: int = 1024) -> tuple[str, float]:
        """Generate response and return (text, latency_ms)."""
        self.load()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        start = time.perf_counter()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=0.0,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        latency_ms = (time.perf_counter() - start) * 1000
        generated = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, latency_ms

    def extract_invoice(self, invoice_text: str) -> tuple[dict | None, str, float]:
        """Run extraction and return (parsed_invoice, raw_output, latency_ms)."""
        self.load()  # Ensure model/tokenizer loaded before building prompt
        prompt = self.build_prompt(invoice_text)
        raw_output, latency = self.generate(prompt)
        parsed = safe_json_parse(raw_output)
        return parsed, raw_output, latency

    def run_full_review(self, invoice_text: str) -> tuple[dict | None, str, float]:
        """Run full review (extraction + verdict) and return (parsed_review, raw_output, latency_ms)."""
        self.load()  # Ensure model/tokenizer loaded before building prompt
        prompt = self.build_prompt(invoice_text)
        raw_output, latency = self.generate(prompt, max_new_tokens=2048)
        parsed = safe_json_parse(raw_output)
        return parsed, raw_output, latency


class ZeroShotExtractor(Baseline):
    """Base model, zero-shot extraction only."""

    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__("zero_shot_extractor", model_path, device=device)

    def build_prompt(self, invoice_text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": invoice_text},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class FewShotExtractor(Baseline):
    """Base model, few-shot extraction."""

    def __init__(self, model_path: str, few_shot_examples: list[dict], device: str = "cuda"):
        super().__init__("few_shot_extractor", model_path, device=device)
        self.few_shot_examples = few_shot_examples

    def build_prompt(self, invoice_text: str) -> str:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for ex in self.few_shot_examples:
            messages.append({"role": "user", "content": ex["text"]})
            messages.append({"role": "assistant", "content": json.dumps(ex["invoice"], ensure_ascii=False)})

        messages.append({"role": "user", "content": invoice_text})
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class FineTunedExtractor(Baseline):
    """QLoRA fine-tuned extractor."""

    def __init__(self, model_path: str, adapter_path: str, device: str = "cuda"):
        super().__init__("fine_tuned_extractor", model_path, adapter_path, device)

    def build_prompt(self, invoice_text: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": invoice_text},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class ZeroShotReviewer(Baseline):
    """Base model, zero-shot full review (extraction + verdict in one shot)."""

    def __init__(self, model_path: str, device: str = "cuda"):
        super().__init__("zero_shot_reviewer", model_path, device=device)

    def build_prompt(self, invoice_text: str) -> str:
        messages = [
            {"role": "system", "content": REVIEW_PROMPT},
            {"role": "user", "content": invoice_text},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


class RAGReviewer(Baseline):
    """Base model + RAG over policy clauses."""

    def __init__(self, model_path: str, policy_index, embed_model, device: str = "cuda"):
        super().__init__("rag_reviewer", model_path, device=device)
        self.policy_index = policy_index
        self.embed_model = embed_model
        self.policy_clauses = []

    def retrieve_clauses(self, invoice_text: str, k: int = 3) -> list[str]:
        """Retrieve top-k relevant policy clauses."""
        query_emb = self.embed_model.encode([invoice_text])
        distances, indices = self.policy_index.search(query_emb, k)
        return [self.policy_clauses[i] for i in indices[0]]

    def build_prompt(self, invoice_text: str) -> str:
        retrieved = self.retrieve_clauses(invoice_text)
        policy_context = "\n\n".join(retrieved) if retrieved else "No relevant clauses retrieved."

        system = REVIEW_PROMPT + f"\n\nRelevant policy clauses:\n{policy_context}"
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": invoice_text},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def run_full_review(self, invoice_text: str) -> tuple[dict | None, str, float]:
        """Override to ensure clauses are retrieved for this specific invoice."""
        prompt = self.build_prompt(invoice_text)
        raw_output, latency = self.generate(prompt, max_new_tokens=2048)
        parsed = safe_json_parse(raw_output)
        return parsed, raw_output, latency


def build_few_shot_examples(data_path: str, n: int = 3) -> list[dict]:
    """Load n examples from sft_train.jsonl for few-shot prompting."""
    examples = []
    with open(data_path) as f:
        for line in f:
            if len(examples) >= n:
                break
            ex = json.loads(line)
            # sft format has messages: system, user, assistant
            messages = ex["messages"]
            user_msg = next(m["content"] for m in messages if m["role"] == "user")
            asst_msg = next(m["content"] for m in messages if m["role"] == "assistant")
            examples.append({"text": user_msg, "invoice": json.loads(asst_msg)})
    return examples


def load_rag_components(policy_md_path: str):
    """Load FAISS index and sentence transformer for RAG."""
    try:
        from sentence_transformers import SentenceTransformer
        import faiss
        import numpy as np

        # Parse policy.md into clauses
        clauses = []
        with open(policy_md_path) as f:
            content = f.read()

        # Split by clause headers
        import re
        for match in re.finditer(r"## (P-\d+) (.+?)\n(.+?)(?=\n## |\Z)", content, re.DOTALL):
            clause_id, title, text = match.groups()
            clauses.append(f"## {clause_id} {title}\n{text.strip()}")

        if not clauses:
            return None, None, []

        embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        embeddings = embed_model.encode(clauses)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        faiss.normalize_L2(embeddings)
        index.add(embeddings.astype("float32"))

        return index, embed_model, clauses
    except ImportError:
        return None, None, []


def create_baselines(config: dict, device: str = "cuda") -> dict[str, Baseline]:
    """Factory to create all baselines from config."""
    model_path = config["model"]
    adapter_path = config.get("adapter_path")
    data_dir = config.get("data_dir", "data/processed")

    baselines = {}

    # Zero-shot extractor
    baselines["zero_shot"] = ZeroShotExtractor(model_path, device)

    # Few-shot extractor
    few_shot_examples = build_few_shot_examples(f"{data_dir}/sft_train.jsonl", n=3)
    baselines["few_shot"] = FewShotExtractor(model_path, few_shot_examples, device)

    # Fine-tuned extractor (if adapter exists)
    if adapter_path:
        baselines["fine_tuned"] = FineTunedExtractor(model_path, adapter_path, device)

    # Zero-shot reviewer (single-agent baseline)
    baselines["zero_shot_reviewer"] = ZeroShotReviewer(model_path, device)

    # RAG reviewer
    policy_index, embed_model, policy_clauses = load_rag_components(f"{data_dir}/policy.md")
    if policy_index is not None:
        rag = RAGReviewer(model_path, policy_index, embed_model, device)
        rag.policy_clauses = policy_clauses
        baselines["rag_reviewer"] = rag

    return baselines