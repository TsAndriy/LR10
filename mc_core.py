
import json, os, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def choice_logits(model, tok, dev, rows, max_len):
    """rows: список {"text","question","choices"}. Повертає тензор (len(rows), Cmax); порожні місця = -1e4."""
    a, b, pos = [], [], []
    for bi, r in enumerate(rows):
        for ci, ch in enumerate(r["choices"]):
            a.append(f'{r["question"]} | {ch}'); b.append(r["text"]); pos.append((bi, ci))
    enc = tok(a, b, truncation="longest_first", max_length=max_len, padding=True, return_tensors="pt").to(dev)
    lg = model(**enc).logits.squeeze(-1).float()
    out = torch.full((len(rows), max(len(r["choices"]) for r in rows)), -1e4, device=lg.device)
    out[[p[0] for p in pos], [p[1] for p in pos]] = lg
    return out

def load_mc(model_dir, dev):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval()
    cp = f"{model_dir}/calib.json"
    T = json.load(open(cp))["temperature"] if os.path.exists(cp) else 1.0
    return tok, model, T

@torch.no_grad()
def probs(model, tok, dev, T, max_len, text, question, choices):
    """Повертає (ймовірності варіантів, кількість вхідних токенів)."""
    lg = choice_logits(model, tok, dev, [{"text": text, "question": question, "choices": choices}], max_len)[0]
    n = sum(len(tok(f"{question} | {c}", text, truncation="longest_first", max_length=max_len)["input_ids"])
            for c in choices)
    return torch.softmax(lg / T, -1).cpu().tolist(), n
