import argparse, json, os, random
from datasets import load_dataset
from config import MC_DATA_FILE

ap = argparse.ArgumentParser()
ap.add_argument("--boolq", type=int, default=10000);
ap.add_argument("--ag", type=int, default=5000);
ap.add_argument("--emotion", type=int, default=4000); a = ap.parse_args()
rnd = random.Random(0)

def load(*names, **kw):
    for n in names:                      # на випадок різних назв датасету на Hub
        try: return load_dataset(n, **kw)
        except Exception as e: print("не вдалося", n, "->", str(e)[:80])
    raise SystemExit("датасет недоступний")

rows = []
bq = load("google/boolq"); pool = [x for sp in ("train", "validation") for x in bq[sp]]; rnd.shuffle(pool)
for x in pool[:a.boolq]:
    rows.append({"text": x["passage"], "question": x["question"].strip().capitalize().rstrip("?") + "?",
                 "choices": ["no", "yes"], "label": int(x["answer"]), "source": "boolq"})

ag = load("fancyzhx/ag_news", "ag_news")["train"]
NAMES = ["World news", "Sports", "Business", "Science and technology"]
QS = ["What is the topic of this news article?", "Which category does this news belong to?",
      "What is this article about?"]
idx = list(range(len(ag))); rnd.shuffle(idx)
for i in idx[:a.ag]:
    x = ag[i]
    rows.append({"text": x["text"], "question": rnd.choice(QS), "choices": NAMES,
                 "label": int(x["label"]), "source": "ag_news"})

EM = ["sadness", "joy", "love", "anger", "fear", "surprise"]
EQS = ["Which emotion does this text express?", "What is the main emotion of the author?"]
emo = load("dair-ai/emotion", "emotion")["train"]
idx = list(range(len(emo))); rnd.shuffle(idx)
for i in idx[:a.emotion]:
    x = emo[i]
    rows.append({"text": x["text"], "question": rnd.choice(EQS), "choices": EM,
                 "label": int(x["label"]), "source": "emotion"})

rnd.shuffle(rows)
os.makedirs(os.path.dirname(MC_DATA_FILE), exist_ok=True)
with open(MC_DATA_FILE, "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
from collections import Counter
print("записано", len(rows), Counter(r["source"] for r in rows))
