# Sanskrit → English NMT — IndicTrans2 (LoRA fine-tuned)

Fine-tunes the pretrained **IndicTrans2** distilled 200M model on the provided 10k parallel
corpus with **LoRA**, for Sanskrit→English translation. The adapter is merged into the base
weights for fast inference.

## Results

| Metric | Dev | Public Test |
|---|---|---|
| BLEU (default NLTK) | **0.2525** | **0.2432** |
| BERTScore F1 (`rescale_with_baseline=True`) | **0.5903** | † |
| Inference time (1000 sents, beam 8) | 43.8 s (44 ms/sent) | — |
| Merged parameters | 211,780,608 | 211,780,608 |

† Test BERTScore uses the identical code path; it needs internet to fetch `roberta-large`,
so report it from your run environment.

Best checkpoint at **epoch 8** (BLEU-based early stopping; trained 12 epochs). Per-epoch
progression is embedded in the notebook outputs and shown in the report.

## Files

```
Sanskrit_English_IndicTrans2_finetune.ipynb   # full pipeline, executed (outputs embedded)
submission.csv                                # test-set predictions (Source_id, Sentence_en)
report/report_IndicTrans2_finetune.pdf        # IEEE double-column report
adapter/                                       # LoRA adapter + IndicTrans2 tokenizer files
report_src/                                    # report LaTeX source + figure
```

## Method (summary)

- **Base model:** `ai4bharat/indictrans2-indic-en-dist-200M` (indic→en).
- **LoRA:** rank 64, α 128, dropout 0.05, on all linear layers — 25.95M trainable (10.9%).
- **Training:** bf16, cosine LR (2e-4, 5% warmup), weight decay 0.01, label smoothing 0.1,
  batch 32, up to 20 epochs with BLEU-based early stopping (patience 4); best-by-BLEU checkpoint.
- **Inference:** beam 8 with length penalty + `no_repeat_ngram_size=3`; LoRA merged into base and
  KV cache enabled.

## How to run

1. Place the provided `Data_to_Students/` at the repo root (or edit `DATA_DIR`).
2. Add your HuggingFace token as a Colab secret `HF_TOKEN` and accept access to the model page.
3. `Runtime → Run all` (a GPU is required; the notebook pins the versions it needs).

## Evaluating on the private test set (5 July)

Use the **"Inference on a new / private test set"** cell: set `PRIVATE_TEST_SA` to the released
Sanskrit filename and run it — no retraining needed.

## Pre-trained model disclosure

The translation model is IndicTrans2 (above), fine-tuned with LoRA **only** on the provided data.
`roberta-large` is used solely by the assignment-mandated `bert-score` metric for evaluation — it
is not part of the translation model. No external data, no external APIs.
