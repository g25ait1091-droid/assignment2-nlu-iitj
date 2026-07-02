# Sanskrit → English NMT (IIT Jodhpur — NLU Assignment 2)

A **custom Transformer** encoder–decoder for Sanskrit-to-English translation, trained
**from scratch** on the provided 10k parallel corpus. No pre-trained models in the
translation system, no external data, no external APIs.

## Results (beam = 5)

| Metric | Dev | Public Test |
|---|---|---|
| BLEU (default NLTK) | **0.1107** | **0.1053** |
| BERTScore F1 (`rescale_with_baseline=True`) | **0.3659** | † |
| Inference time (1000 sents) | 101.2 s | 102.3 s |
| Trainable parameters | 3,764,736 | 3,764,736 |

† Test BERTScore uses the identical code path; it needs internet to fetch `roberta-large`.

Trained 34k steps with dev-BLEU early stopping (best at step 24k); loss 8.89 → 2.27.

## Model

Compact by design (30% of the grade is parameter/latency efficiency):
joint 8k SentencePiece BPE, `d_model=192`, 6 heads, `d_ff=384`, 3+3 layers, dropout 0.3,
label smoothing 0.1, **3-way tied embeddings** (encoder = decoder = output projection),
Noam schedule, beam search with GNMT length normalization. Multi-head attention is
implemented from scratch.

## Repository layout

```
Sanskrit_English_NMT.ipynb   # full pipeline (training + evaluation), outputs embedded
submission.csv               # predictions on the public test set
report/report_*.pdf          # IEEE double-column report
artifacts/                   # trained checkpoint + tokenizer (reproduce inference w/o retraining)
```

## How to run

1. Place the provided dataset folder `Data_to_Students/` at the repo root (contains
   `train_sa_10000.csv`, `train_en_10000.csv`, `dev_*`, `test_*`), or edit `cfg.data_dir`.
2. Open the notebook and run all cells. Dependencies install in the first cell. A GPU is
   recommended (full training < ~1 hour; it auto-detects CUDA/CPU).

## Evaluating on the private test set (in-class, 5 July)

You do **not** need to retrain. In the notebook, go to
**"14 · Inference on a new / private test set"**, set

```python
PRIVATE_TEST_SA = "<released_private_test_sa>.csv"   # the released Sanskrit file
PRIVATE_TEST_EN = None                               # or the gold English file, if provided
```

and run that single cell. It reloads `artifacts/best_model.pt` + `artifacts/spm_joint.model`,
runs beam-search inference, and writes `submission.csv`. If a gold file is provided it also
prints BLEU (and BERTScore where `roberta-large` is reachable). The loader auto-detects any
`*test*sa*.csv` in `cfg.data_dir` if the filename differs.

## Reproducibility

Fixed seed (42); deterministic tokenizer; single self-contained notebook. The only
pre-trained model anywhere in the pipeline is `roberta-large`, used **only** by the
assignment-mandated `bert-score` metric for evaluation — it is not part of the model.
