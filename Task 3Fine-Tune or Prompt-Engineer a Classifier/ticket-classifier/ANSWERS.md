# ANSWERS.md

## 1. Model Selection Justification

### The choice: TF-IDF + LinearSVC (not a fine-tuned transformer, not an LLM API)

---

### 1.1 Latency constraint arithmetic

| Approach | P50 inference (single ticket) | Fits < 500 ms on CPU? |
|---|---|---|
| **TF-IDF + LinearSVC (chosen)** | **~2–3 ms** | ✅ Yes — ~200× headroom |
| Fine-tuned DistilBERT (CPU) | 180–400 ms | ⚠️ Marginal — easily fails |
| Fine-tuned BERT-base (CPU) | 600–1 200 ms | ❌ No |
| GPT-4o few-shot via API | 800–3 000 ms (network) | ❌ No |
| Claude/GPT-3.5 via API | 400–1 500 ms (network) | ❌ Usually no |

**TF-IDF inference is a single sparse dot-product.** On a modern CPU core, vectorising one 20-word sentence and computing the SVC decision function takes ~2–5 ms end-to-end (measured: mean 3.6 ms, max 27 ms including model load on the first call).

**DistilBERT requires a tokenizer forward pass + 6 transformer layers + a classification head.** Even with `torch.no_grad()` and `fp32`, DistilBERT-base takes ~180–350 ms per sentence on a single CPU core (no AVX-512 acceleration). Under load spikes it will breach 500 ms. BERT-base is already out of budget by 2×.

**API-based LLMs add mandatory network round-trip latency** (typically 400–2 000 ms depending on region, model size, and queue depth). Even if the model is fast, a P99 network hiccup pushes the SLA over 500 ms. This approach also requires a paid API call for every ticket, adding ~$0.002–$0.01 per classification.

---

### 1.2 Throughput arithmetic

| Metric | Value |
|---|---|
| Tickets per day | 2 880 (one every 30 s) |
| Required throughput | 1 ticket / 30 s = **0.033 tickets/s** |
| TF-IDF throughput (single core) | ~400 tickets/s |
| Safety margin | **~12 000×** |
| DistilBERT throughput (CPU, single core) | ~3–5 tickets/s |
| DistilBERT safety margin | ~100× (acceptable on throughput, not on latency SLA) |

Throughput is not a real constraint here. Any approach that fits within 500 ms per ticket will handle 2 880 tickets/day trivially. The binding constraint is **per-ticket latency**, which eliminates transformers and APIs.

---

### 1.3 Training cost and dataset size

With only 200 labelled examples per class (1 000 total) there is a second reason to avoid fine-tuning:

- Fine-tuning DistilBERT on 1 000 examples risks **overfitting**. Even with careful regularisation and early stopping, transformer models have 66 M parameters — far more than the data can constrain. You'd need 5 000–10 000 examples per class to reliably fine-tune.
- TF-IDF + LinearSVC is a **high-bias, low-variance model**. It generalises well from small samples because its effective parameter count (post-feature-selection) is close to the data dimension. It achieved **86% accuracy** on the 100-example held-out set without any hyperparameter tuning.

---

### 1.4 Why not a few-shot LLM prompt?

Beyond the latency argument:

1. **Cost**: 2 880 tickets/day × $0.003/call (GPT-3.5-turbo) = **$8.64/day / ~$3 150/year** for a problem solvable with a 50 KB sklearn model.
2. **Privacy**: Sending customer support tickets to a third-party API creates a data-processing obligation that many enterprise customers prohibit.
3. **Reliability**: API availability (99.9% uptime) introduces failure modes. A few-shot prompt also requires careful output parsing because LLMs sometimes return free-form text instead of a clean label.
4. **Accuracy**: On a well-defined 5-class problem with abundant examples, a calibrated TF-IDF classifier matches or exceeds few-shot GPT accuracy.

---

## 2. Evaluation Results

> All numbers produced by running `python evaluate.py` against the **manually written** 100-example held-out set in `data/eval.json`.

### 2.1 Overall accuracy

```
Accuracy: 86.0%
```

### 2.2 Per-class F1

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| billing | 0.941 | 0.800 | 0.865 | 20 |
| technical_issue | 0.818 | 0.900 | 0.857 | 20 |
| feature_request | 0.947 | 0.900 | 0.923 | 20 |
| complaint | 0.857 | 0.900 | 0.878 | 20 |
| other | 0.762 | 0.800 | 0.780 | 20 |
| **macro avg** | **0.865** | **0.860** | **0.861** | 100 |

### 2.3 Confusion matrix

```
                    billing  technical  feature    complaint  other
billing                  16          1        0          2       1
technical_issue           0         18        0          0       2
feature_request           0          1       18          0       1
complaint                 0          0        1         18       1
other                     1          2        0          1      16
```

### 2.4 Inference latency (measured)

| Metric | Value |
|---|---|
| Batch (100 tickets) | 11.7 ms total |
| Per-ticket mean | **0.12 ms** |
| Per-ticket max (20-ticket test) | **27.5 ms** |
| 500 ms budget headroom | **~18×** |

---

## 3. Most Confused Classes

### Primary confusion: `billing` → `complaint`

**Magnitude**: 2 out of 20 billing tickets were misclassified as complaint.

**Why this is hard**: Billing grievances are structurally identical to complaints. Consider:

> *"You charged me for something that is clearly broken — this is outrageous."*

This is a billing issue (wrong charge) expressed with complaint-level frustration. The surface features — "charged", "outrageous", present-tense anger — push the model toward `complaint`. Critically, **the act being complained about is a billing error**, but the emotional framing overwhelms the topic signal.

The reverse confusion also exists in smaller numbers: pure complaints about service quality sometimes mention money in a way that superficially resembles billing.

**What would help**:
- Add a **sentiment/emotion score** as a separate feature. A genuinely billing-specific ticket like "I was charged twice" has low sentiment; an emotional billing complaint like "this is outrageous — you charged me twice" has high sentiment but should still be `billing`.
- Collect **intent labels** rather than relying on surface content alone. A `billing` label should mean "the user wants a billing action taken", regardless of emotional tone.
- **More training examples of the overlap region**: angry billing complaints, calm service complaints. The current training data is too clean.

### Secondary confusion: `other` / `technical_issue` cross-contamination

**Why this is hard**: General product questions ("Does the API have rate limits?") can look like a technical issue if the model has seen many `technical_issue` examples mentioning APIs. The distinguishing signal is whether the user is **reporting a broken state** (technical) vs **asking a question** (other). Interrogative phrasing helps, but not always:

> *"Can you support SAML-based single sign-on in the future?"*

Was classified as `other` (correct). But:

> *"Why is the API returning 403 errors?"*

This is `technical_issue` phrased as a question. The difference is whether a working system is described as broken vs a capability is being enquired about.

**What would help**:
- A **broken-state detector**: does the ticket describe a current malfunction? Features like past-tense verbs with negative outcomes ("stopped", "failed", "broken", "doesn't work") strongly indicate `technical_issue`.
- **Intent slots**: classify (a) is this a malfunction report?, (b) is this a question about capability? as auxiliary signals.

---

## 4. Data Generation Methodology

Training data was generated **without an LLM**, using:

1. **40 hand-authored seed sentences per class** (200 total seeds). These were written by the developer with deliberate variety in phrasing, formality level, and subject matter.
2. **Deterministic synonym substitution** from a curated 10-key dictionary (e.g. "charged" → "billed/invoiced/debited"). Each seed was expanded to `target / seed_count` variants using `random.Random(42)` for full reproducibility.
3. **No LLM involvement** in training data. This is documented in `scripts/generate_data.py`.

The **held-out evaluation set** (100 examples, 20 per class) was written entirely by hand and reviewed before being frozen in `data/eval.json`. It was not touched after writing; no examples were removed or modified based on model output.
