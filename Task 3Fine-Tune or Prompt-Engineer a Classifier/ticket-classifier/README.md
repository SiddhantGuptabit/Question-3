# Ticket Classifier

A production-grade customer-support ticket classifier that assigns one of five labels:

| Label | Example |
|---|---|
| `billing` | "I was charged twice for the same subscription in March." |
| `technical_issue` | "The export to CSV button does nothing when I click it." |
| `feature_request` | "It would be great to have a dark mode option." |
| `complaint` | "Your service went down during a live client demo. Unacceptable." |
| `other` | "Do you have a student or non-profit discount?" |

**Accuracy: 86.0%** · **Macro F1: 0.861** · **Mean inference: 0.12 ms/ticket**

---

## Quick start

```bash
# 1. Install dependencies
pip install scikit-learn numpy

# 2. Generate training data
python scripts/generate_data.py

# 3. Train the model
python ticket_classifier.py train

# 4. Classify a ticket
python ticket_classifier.py predict "I was charged twice this month"

# 5. Evaluate on held-out test set
python evaluate.py

# 6. Run tests
python -m pytest tests/ -v
# or without pytest:
python tests/run_tests.py
```

---

## Project layout

```
ticket-classifier/
├── ticket_classifier.py      # Core classifier (train + predict)
├── evaluate.py               # Evaluation: accuracy, F1, confusion matrix
├── ANSWERS.md                # Model choice justification + analysis
│
├── data/
│   ├── train.json            # 1 000 training examples (200 per class)
│   └── eval.json             # 100 held-out evaluation examples (manually written)
│
├── models/
│   └── classifier.pkl        # Trained model (created by train step)
│
├── scripts/
│   └── generate_data.py      # Deterministic data generator (no LLM)
│
└── tests/
    ├── test_classifier.py    # pytest test suite
    └── run_tests.py          # Standalone test runner (no pytest needed)
```

---

## Model: TF-IDF + LinearSVC

### Architecture

```
Raw text
   │
   ├─ TF-IDF (word unigrams + bigrams, max 20k features, sublinear_tf)
   │
   └─ TF-IDF (char 3-5grams,          max 30k features, sublinear_tf)
         │
     FeatureUnion  ─────►  CalibratedClassifierCV(LinearSVC, C=0.5)
```

Two TF-IDF streams are concatenated (word-level and character-level). Character n-grams handle typos and domain jargon. LinearSVC provides fast training and near-zero-latency inference.

### Why not DistilBERT / BERT?

**Latency**: DistilBERT takes 180–400 ms per ticket on a single CPU core. The constraint is < 500 ms — that's only 1.25–2.8× headroom, which any load spike will eliminate. TF-IDF inference is ~2–3 ms, giving **~200× headroom**.

**Data**: Fine-tuning a 66 M-parameter transformer on 1 000 examples is prone to overfitting. LinearSVC generalises reliably at this scale.

See `ANSWERS.md` for full latency and throughput calculations.

---

## Evaluation results

```
Overall accuracy:  86.0%

Class                Precision   Recall      F1   Support
---------------------------------------------------------
billing                  0.941    0.800   0.865        20
technical_issue          0.818    0.900   0.857        20
feature_request          0.947    0.900   0.923        20
complaint                0.857    0.900   0.878        20
other                    0.762    0.800   0.780        20
---------------------------------------------------------
macro avg                0.865    0.860   0.861

Confusion matrix (rows=true, cols=predicted):
                billing  technical  feature  complaint  other
billing              16          1        0          2      1
technical_issue       0         18        0          0      2
feature_request       0          1       18          0      1
complaint             0          0        1         18      1
other                 1          2        0          1     16
```

### Most confused pair: `billing` → `complaint`

Billing grievances expressed with frustration ("you charged me for something broken — this is outrageous!") look like complaints at the surface level. The fix is sentiment-aware features or intent labelling. See `ANSWERS.md §3` for full analysis.

---

## Latency benchmark

```
Test                     Result
---------------------------------------
Mean (20 tickets)        3.6 ms         ✓ < 500 ms
Max  (20 tickets)        27.5 ms        ✓ < 500 ms
Batch (100 tickets)      11.7 ms total  ✓
Throughput               ~400 tickets/s
Daily capacity needed    2 880 tickets/day ≈ 0.033 tickets/s
```

---

## Data generation

Training data was produced **without any LLM**, using:

1. 40 hand-authored seed sentences per class (200 seeds total)
2. Deterministic synonym substitution with `random.Random(42)`
3. Expansion to 200 examples per class

The evaluation set (100 examples) was **written entirely by hand** and frozen before any model training. Full methodology in `scripts/generate_data.py` and `ANSWERS.md §4`.

---

## Requirements

```
scikit-learn>=1.3
numpy>=1.24
pytest>=7.0  (optional, for test runner)
```

No GPU required. No transformer models. No external API calls.
