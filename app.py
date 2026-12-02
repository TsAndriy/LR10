import pandas as pd, streamlit as st, torch
from config import MC_MODEL_DIR, MAX_LEN_MC, SERVED_MODEL_NAME
from mc_core import load_mc, probs

st.set_page_config(page_title="Decision model", layout="wide")

@st.cache_resource
def load():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return (*load_mc(MC_MODEL_DIR, dev), dev)

tok, model, T, dev = load()
st.title("Decision model: noul + choice")
st.caption(f"Модель: {SERVED_MODEL_NAME} · пристрій: {dev} · температура калібрації T={T} · мова: англійська")

EXAMPLE = ("Hello! I was charged twice for my monthly subscription. Please refund the extra payment. "
           "The account itself works fine, but I have been unable to reach your support for three days.")
text = st.text_area("Текст (state)", EXAMPLE, height=150)
st.write("Питання. **type**: `noul` (так/ні) або `choice` (вибір). Для `choice` варіанти пишіть через `|`, "
         "у вигляді `назва: опис` або просто `назва`.")
qdf = st.data_editor(pd.DataFrame({
    "name": ["department", "wants_refund", "is_angry"],
    "type": ["choice", "noul", "noul"],
    "instructions": ["Which team should handle this request?",
                     "Is the customer explicitly asking for a refund?", "Is the customer angry?"],
    "options": ["billing: payments and refunds | technical: bugs and outages | sales: prices and contracts | other",
                "", ""]}),
    column_config={"type": st.column_config.SelectboxColumn(options=["noul", "choice"])},
    num_rows="dynamic", width='stretch', hide_index=True)

if st.button("Класифікувати", type="primary"):
    answers, used = {}, 0
    for i, r in qdf.iterrows():
        name, typ, q = r["name"] or f"q{i}", r["type"], r["instructions"]
        if not q: continue
        if typ == "noul":
            p, n = probs(model, tok, dev, T, MAX_LEN_MC, text, q, ["no", "yes"]); used += n
            answers[name] = {"type": "noul", "noul": round(p[1], 4)}
            c1, c2, c3 = st.columns([3, 4, 2])
            c1.markdown(f"**{name}** · noul  \n{q}")
            c2.progress(p[1], text=f"P(yes) = {p[1]:.1%}")
            c3.markdown(("🟢 **Так**" if p[1] > .5 else "🔴 **Ні**") + f"  \nвпевненість {max(p):.1%}")
        else:
            opts = [o.strip() for o in (r["options"] or "").split("|") if o.strip()]
            if len(opts) < 2: st.warning(f"{name}: для choice потрібно щонайменше 2 варіанти"); continue
            keys = [o.split(":")[0].strip() for o in opts]
            p, n = probs(model, tok, dev, T, MAX_LEN_MC, text, q, opts); used += n
            best = max(range(len(p)), key=p.__getitem__)
            answers[name] = {"type": "choice", "choice": keys[best],
                             "probabilities": {k: round(v, 4) for k, v in sorted(zip(keys, p), key=lambda x: -x[1])},
                             "confidence": round(p[best], 4)}
            st.markdown(f"**{name}** · choice — {q}  \n--> **{keys[best]}** (впевненість {p[best]:.1%})")
            st.bar_chart(pd.Series(dict(zip(keys, p))), height=160)
    st.subheader("Відповідь у форматі /v1/systemone")
    st.json({"model": SERVED_MODEL_NAME, "answers": answers,
             "usage": {"input_tokens": used, "output_tokens": 0}})
