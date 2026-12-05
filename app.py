import pandas as pd
import streamlit as st
from nb_engine import CLASSES, MAILBOX, NaiveBayes, log

st.set_page_config(page_title="Naive Bayes mailbox", page_icon="✉️", layout="wide")
st.title("Naive Bayes: a tiny mailbox")

COLOR = {"spam": "#7b4fbf", "ham": "#2f6fdf"}  # the deck colours: spam purple, ham blue
KS = [0, 0.5, 1, 2, 3, 5, 10, 20, 50, 100]
EMAILS = ["כסף עכשיו", "כסף חינם חינם מחר", "שיעור חינם", "מבצע מחר"]
S = st.session_state
S.setdefault("ed", 0)


def fmt(x, view):
    if x is None:
        return "—"
    if view == "Fractions":
        return str(x)
    if view == "Logs":
        return f"{log(x):.2f}"
    return f"{float(x):.4g}"


def red_zero(v):
    return "color:#d62728;font-weight:bold" if v in ("0", "0/1") or v == 0 else ""


def bars(post):
    if post is None:
        st.warning("Both products are 0: nothing to normalize (0/0). Try k > 0.")
        return
    html = "".join(
        f'<div style="display:flex;align-items:center;gap:8px;margin:4px 0;font-size:20px">'
        f'<b style="width:60px">{y}</b><div style="flex:1;background:#eee;height:28px">'
        f'<div style="width:{100 * float(post[y]):.1f}%;background:{COLOR[y]};height:28px"></div></div>'
        f'<b style="width:70px;text-align:right">{100 * float(post[y]):.1f}%</b></div>' for y in CLASSES)
    st.html(html)


top = st.columns([3, 2])
k = top[0].select_slider("Laplace smoothing k", KS, 0,
                         help="P(w | y) = (count(w, y) + k) / (words in y + k · vocabulary size). k = 0: plain counting.")
view = top[1].radio("Show numbers as", ["Fractions", "Decimals", "Logs"], horizontal=True)

tab_mail, tab_cls, tab_about = st.tabs(["Mailbox", "Classify", "About"])

with tab_mail:
    left, right = st.columns([2, 3])
    with left:
        st.subheader("Training emails")
        if st.button("Reset to the lesson mailbox"):
            S.ed += 1
        df = st.data_editor(pd.DataFrame(MAILBOX, columns=["label", "text"]), num_rows="dynamic",
                            key=f"mail{S.ed}", width="stretch", hide_index=True,
                            column_config={"label": st.column_config.SelectboxColumn(options=CLASSES, required=True)})
    mails = [(r.label, str(r.text)) for r in df.itertuples() if r.label in CLASSES and str(r.text).strip()]
    S.mails = mails
    m = NaiveBayes(mails, k)
    with right:
        st.subheader(f"Word tables (k = {k:g})")
        st.caption(f"Vocabulary: {len(m.vocab)} words · words in spam: {m.total['spam']} · words in ham: "
                   f"{m.total['ham']} · prior: spam {fmt(m.prior('spam'), view)}, ham {fmt(m.prior('ham'), view)}")
        t = pd.DataFrame({"word": m.vocab,
                          "count in spam": [m.counts["spam"][w] for w in m.vocab],
                          "count in ham": [m.counts["ham"][w] for w in m.vocab],
                          "P(word | spam)": [fmt(m.p(w, "spam"), view) for w in m.vocab],
                          "P(word | ham)": [fmt(m.p(w, "ham"), view) for w in m.vocab]})
        st.dataframe(t.style.map(red_zero, subset=["P(word | spam)", "P(word | ham)"]), hide_index=True,
                     width="stretch")
        st.caption("Red = probability 0: one such word sends the whole product of its class to 0.")

with tab_cls:
    m = NaiveBayes(S.get("mails", MAILBOX), k)
    c = st.columns([3, 2])
    pick = c[1].radio("Lesson emails", EMAILS, horizontal=True)
    text = c[0].text_input("New email (words separated by spaces)", pick, key=f"txt_{pick}")
    rows = m.steps(text)
    tab = pd.DataFrame([{
        "word": "(prior)" if r["word"] is None else r["word"] + ("" if r["known"] else "  (not in vocabulary: skipped)"),
        "P(w | spam)": fmt(r["p"]["spam"], view), "P(w | ham)": fmt(r["p"]["ham"], view),
        "spam so far": fmt(r["run"]["spam"], view), "ham so far": fmt(r["run"]["ham"], view),
        "leader": ("tie" if r["run"]["spam"] == r["run"]["ham"] else
                   max(CLASSES, key=lambda y: r["run"][y]))} for r in rows])
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Step 1: multiply, word by word")
        st.dataframe(tab.style.map(red_zero, subset=["P(w | spam)", "P(w | ham)", "spam so far", "ham so far"]),
                     hide_index=True, width="stretch")
    with right:
        j = rows[-1]["run"]
        st.subheader("Steps 2–3: add, then divide")
        st.markdown(f"spam: **{fmt(j['spam'], view)}** · ham: **{fmt(j['ham'], view)}** · "
                    f"sum: **{fmt(j['spam'] + j['ham'], view)}**")
        bars(m.posterior(text))
        st.subheader("P(spam | email) for every k")
        curve = [(kk, NaiveBayes(S.get("mails", MAILBOX), kk).posterior(text)) for kk in [x / 2 for x in range(41)]]
        st.line_chart(pd.DataFrame([(kk, float(p["spam"])) for kk, p in curve if p], columns=["k", "P(spam)"])
                      .set_index("k"), height=260)
        st.caption("k = 0 is plain counting. As k grows, the word tables flatten and the prior decides.")

with tab_about:
    st.markdown("""
**Naive Bayes, bag of words.** Each class has one word table. To classify an email:
1. For each class, multiply the prior by P(word | class) for every word (unknown words are skipped).
2. Add the two products.
3. Divide each product by the sum.

**Laplace smoothing:** pretend every vocabulary word was seen k more times in every class.
`nb_engine.py` holds the code (exact fractions); the HM_09 notebook uses the same engine.
""")
