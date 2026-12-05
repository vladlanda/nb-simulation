# Naive Bayes mailbox

Streamlit app for lesson 9 (Naive Bayes): a tiny mailbox of 6 Hebrew emails (2 spam, 4 ham) that you can edit,
its word tables, and the classification of a new email step by step (multiply, add, divide), with Laplace
smoothing k.

`nb_engine.py` is the engine (standard library only, exact fractions). The Colab exercise HM_09 uses the same code.
Self-check: `python3 nb_engine.py` (checks every mailbox number in the lesson 9 plan).

Tabs:
- **Mailbox:** edit the training emails (label + words), see counts and P(word | class) for the chosen k. Zeros are red.
- **Classify:** type an email (or pick a lesson email). The table is the race: P(w | class) and the running product
  for each class after every word, and who leads. Then the sum, the normalized bars, and P(spam | email) for k = 0–20.
- Numbers can be shown as fractions, decimals or natural logs.

## Run

```bash
uv sync
uv run streamlit run app.py
```

## Lecture demos (measured, lesson mailbox)

| Demo | Settings | Result |
|---|---|---|
| Inference (א8) | Classify · "כסף עכשיו" · k 0 | spam 1/54, ham 2/243 → spam 69% |
| One zero decides (ב5) | Classify · "כסף חינם חינם מחר" · k 0 | "מחר" has P 0 in spam → ham 100% (ham product 4/19683) |
| Both zero (ב5) | Classify · "מבצע מחר" · k 0 | both products 0: nothing to normalize |
| Smoothing (ג4) | Classify · "כסף חינם חינם מחר" · k 0.5 / 1 / 2 / 5 / 10 / 20 | spam 58% / 56% / 51% / 43% / 39% / 36% → prior 1/3 as k grows |
| Smoothing, other email | "כסף עכשיו" · k 0 / 1 / 10 | spam 69% / 53% / 37% |

## HM_09 (Colab exercise, lesson 9)

`build_hm09.py` builds `moodle/HM_09.ipynb` and `HM_09_solution.ipynb` from this engine. The notebooks get the data
(`MAILBOX`, and `MAILBOX_EN`: an invented English mailbox split 48 / 21 / 21 into train / held-out / test) but not the
`NaiveBayes` class: students write train, joint/posterior, log_joint, accuracy, tune_k, baseline and (bonus) top_words.

```bash
python build_hm09.py nb_engine.py ../../moodle answers_hm09.json
```

Needs `nbformat` (and `nbclient` + `ipykernel` + `matplotlib` to execute the notebooks for a check).
`python build_hm09.py nb_engine.py <dir> --numbers` prints the reference numbers used in the answers.
# nb-simulation
