import json, random, time, numpy as np, torch, torch.nn.functional as F
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from config import *
from mc_core import choice_logits

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
EPOCHS, BS, ACC = 3, 4, 2          # ефективний батч = 8

def load():
    rows = [json.loads(l) for l in open(MC_DATA_FILE, encoding="utf-8")]
    g = defaultdict(list)
    for r in rows: g[r["text"]].append(r)
    texts = list(g); random.Random(42).shuffle(texts); n = len(texts)
    f = lambda ts: [r for t in ts for r in g[t]]
    return f(texts[:int(.8*n)]), f(texts[int(.8*n):int(.9*n)]), f(texts[int(.9*n):])

def shuffled(r):                      # перемішуємо варіанти, щоб модель не вчила позицію відповіді
    perm = random.sample(range(len(r["choices"])), len(r["choices"]))
    return {**r, "choices": [r["choices"][i] for i in perm], "label": perm.index(r["label"])}

@torch.no_grad()
def predict(model, tok, rows, dev):
    model.eval(); out = []
    for i in range(0, len(rows), 8):
        b = rows[i:i+8]
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            lg = choice_logits(model, tok, dev, b, MAX_LEN_MC).cpu().numpy()
        out += [lg[j, :len(r["choices"])] for j, r in enumerate(b)]
    return out

def softmax(x, T):
    z = x / T; z = z - z.max(); e = np.exp(z); return e / e.sum()

def metrics(lgs, rows, T):
    P = [softmax(l, T) for l in lgs]; y = np.array([r["label"] for r in rows])
    conf = np.array([p.max() for p in P]); ok = np.array([p.argmax() for p in P]) == y
    ece = 0
    for lo in np.linspace(0, 1, 10, endpoint=False):
        m = (conf > lo) & (conf <= lo + .1)
        if m.any(): ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return ok.mean(), ece

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va, te = load(); print(len(tr), len(va), len(te), "прикладів train/val/test")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01)
    total = (len(tr) + BS - 1) // BS
    sch = get_linear_schedule_with_warmup(opt, int(.06 * EPOCHS * total / ACC), EPOCHS * total // ACC + 1)
    best = 0
    for ep in range(EPOCHS):
        model.train(); random.shuffle(tr); t0 = time.time()
        for i in range(total):
            b = [shuffled(r) for r in tr[i*BS:(i+1)*BS]]
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                lg = choice_logits(model, tok, dev, b, MAX_LEN_MC)
            loss = F.cross_entropy(lg, torch.tensor([r["label"] for r in b], device=dev)) / ACC
            loss.backward()
            if (i + 1) % ACC == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad()
            if (i + 1) % 100 == 0: print(f"  ep{ep+1} крок {i+1}/{total} loss={loss.item()*ACC:.3f} {time.time()-t0:.0f}с", flush=True)
        acc, _ = metrics(predict(model, tok, va, dev), va, 1.0); print(f"epoch {ep+1}: val acc={acc:.4f}")
        if acc >= best: best = acc; model.save_pretrained(MC_MODEL_DIR); tok.save_pretrained(MC_MODEL_DIR)

    model = AutoModelForSequenceClassification.from_pretrained(MC_MODEL_DIR).to(dev)
    lv, lt = predict(model, tok, va, dev), predict(model, tok, te, dev)
    T = min([0.5, 1, 1.5, 2, 3, 4, 6, 8], key=lambda t: metrics(lv, va, t)[1])
    json.dump({"temperature": T}, open(f"{MC_MODEL_DIR}/calib.json", "w")); print("обрано T =", T)
    src = np.array([r["source"] for r in te])
    for name, t in [("без калібрації", 1.0), (f"T={T}", T)]:
        print(f"TEST [{name}] ВСЬОГО  accuracy={metrics(lt, te, t)[0]:.4f}  ECE={metrics(lt, te, t)[1]:.4f}  generated_tokens=0")
        for s, lab in [("boolq", "noul (BoolQ)"), ("race", "choice (RACE, 4 варіанти)"), ("ag_news", "choice (AG News, 4 класи)"),
                         ("emotion", "choice (Emotion, 6 класів)")]:
            m = np.where(src == s)[0]
            if len(m):
                a, e = metrics([lt[i] for i in m], [te[i] for i in m], t)
                print(f"   {lab}: n={len(m)} accuracy={a:.4f} ECE={e:.4f}")
