# Transformer Encoder from Scratch vs. Fine-Tuned DistilBERT

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Benyormin/transformer-from-scratch-imdb/blob/main/transformer_vs_distilbert_imdb.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)

A Transformer encoder implemented **from scratch in PyTorch**, benchmarked on IMDB sentiment classification against a TF-IDF baseline and a fine-tuned DistilBERT. The project also documents a debugging loop: the small model overfits, the causes are diagnosed, and several fixes are measured over multiple seeds.

## Results

Test set: 25,000 IMDB reviews, evaluated once after all design decisions were made on a separate validation set. The from-scratch model is trained with three seeds.

| Model | Parameters | Test accuracy (%) | F1 (%) | ROC-AUC (%) | Seed std (pp) | Train time (min) | Reviews/s | Device |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.30 M | 90.5 ± 0.4 | 90.5 | 96.6 | - | 0.7 | 1013 | CPU |
| Transformer encoder (from scratch) | 4.24 M | 86.1 ± 0.4 | 85.5 | 94.1 | 0.47 | 2.3 | 5041 | GPU |
| DistilBERT (first 256 tokens) | 66.96 M | 91.2 ± 0.4 | 91.3 | 97.1 | - | 4.8 | 562 | GPU |
| DistilBERT (head+tail truncation) | 66.96 M | **93.4 ± 0.3** | 93.4 | 98.2 | - | 4.8 | 522 | GPU |

The ± is the 95% confidence interval caused by the finite test set. Inference speed is pure model forward time on the listed device, so CPU and GPU rows are not directly comparable. The TF-IDF baseline reads the full review; both Transformers read at most 256 tokens.

![Training curves and accuracy comparison](assets/training_and_accuracy.png)

## Key findings

1. **Head+tail truncation is worth 2.2 points for DistilBERT.** Keeping the first 64 and the last 192 tokens of long reviews instead of the first 256 raises test accuracy from 91.2% to 93.4% (it was also better on the validation set, 93.0% against 91.1%, so the variant can be chosen without looking at the test set). Single seed.
2. **A small Transformer trained from scratch does not beat TF-IDF here.** It reaches 86.1% against 90.5%. Its errors are lopsided: 2,388 positive reviews are predicted negative versus 1,057 the other way round, while TF-IDF and DistilBERT are balanced.
3. **The overfitting is real but cheap fixes do not change accuracy.** Training accuracy reaches about 99% while validation loss is lowest after 1-2 epochs and then nearly doubles. A shorter schedule, head+tail truncation and stronger regularisation all left validation accuracy within noise of the original run. Regularisation did lower the minimum validation loss (0.342 to 0.308), i.e. better-calibrated probabilities, without improving accuracy.
4. **Architecture details made no measurable difference.** Removing positional encoding, using one layer instead of two or four, or using a single attention head all stayed within seed noise. This is consistent with the strong bag-of-words baseline: at this data size the task is mostly lexical.

## Diagnosing the overfitting

![Overfitting diagnosis](assets/overfitting_diagnosis.png)

| Seed | Best validation accuracy at epoch | Lowest validation loss at epoch | Lowest / final validation loss | Final train / validation accuracy |
|---|---|---|---|---|
| 42 | 2 | 2 | 0.325 / 0.634 | 0.988 / 0.878 |
| 43 | 3 | 2 | 0.345 / 0.601 | 0.985 / 0.875 |
| 44 | 3 | 1 | 0.356 / 0.627 | 0.986 / 0.879 |

About 91% of the 4.24 M parameters (3.84 M) are in the word-embedding table, learned from only 22,500 reviews. In addition, 29.5% of the training reviews are longer than 256 tokens and get truncated. Validation loss rises much faster than validation accuracy falls: the model becomes over-confident rather than much less accurate.

Each fix was added on top of the previous one and compared on validation accuracy (mean ± std over three seeds):

| Rung | Change | Validation accuracy (%) | Min. validation loss | Gain vs. previous (pp) |
|---|---|---|---|---|
| A | initial run, 8 epochs | 88.47 ± 0.40 | 0.342 | - |
| B | + 3-epoch schedule | 88.16 ± 0.08 | 0.354 | -0.31 |
| C | + head+tail truncation | 88.45 ± 0.13 | 0.331 | +0.29 |
| D | + dropout 0.3, token dropout 0.2, weight decay 0.05, label smoothing 0.1 | 88.45 ± 0.23 | 0.308 | 0.00 |

No rung beat the initial run on validation accuracy, so the initial model is the final one (some figures therefore show two identical "initial" and "final" bars). Accuracy by review length shows the from-scratch model is weakest on the longest reviews (roughly 81% on the longest quartile versus about 90% for TF-IDF).

![Fix ladder](assets/fix_ladder.png)

## Ablations

Each variant changes one component and is trained with three seeds. Differences are paired per seed; a change counts as clear only if the mean difference exceeds twice its standard error.

| Variant | Validation accuracy (%) | Difference (pp) | Verdict |
|---|---|---|---|
| final configuration | 88.47 ± 0.40 | - | - |
| no positional encoding | 88.32 ± 0.46 | -0.15 | within noise |
| 1 layer | 88.55 ± 0.06 | +0.08 | within noise |
| 4 layers | 88.36 ± 0.29 | -0.11 | within noise |
| 1 attention head | 88.40 ± 0.14 | -0.07 | within noise |

![Ablations](assets/ablations.png)

More figures: [accuracy by review length](assets/accuracy_by_length.png), [confusion matrices](assets/confusion_matrices.png), [attention example](assets/attention_example.png), [review lengths](assets/review_lengths.png).

## What is implemented

| Component | Details |
|---|---|
| Positional encoding | fixed sinusoidal |
| Attention | scaled dot-product with padding mask |
| Multi-head attention | fused QKV projection, output projection |
| Encoder block | pre-LayerNorm, GELU feed-forward, residual connections |
| Classifier | masked mean pooling, token dropout (random words replaced by `<unk>` while training) |
| Training | AdamW, warm-up plus linear decay, gradient clipping, best-epoch selection on validation accuracy |
| Baselines | TF-IDF (1-2 grams) + logistic regression, DistilBERT (`distilbert-base-uncased`) |

**Correctness checks** (run in the notebook before training): attention rows sum to 1 and padding gets zero weight; the multi-head attention layer matches PyTorch's `nn.MultiheadAttention` within 1e-5 when given the same weights; model outputs do not change when extra padding is appended.

```mermaid
flowchart LR
    A[Review text] --> B[Word tokenizer<br/>30k vocabulary]
    B --> C[Embedding x sqrt d<br/>+ sinusoidal positions]
    C --> D[N x encoder block<br/>LayerNorm, multi-head attention, residual<br/>LayerNorm, feed-forward, residual]
    D --> E[LayerNorm]
    E --> F[Masked mean pooling]
    F --> G[Linear layer<br/>positive or negative]
```

Configuration: `d_model=128`, 4 heads, 2 layers, `d_ff=512`, dropout 0.2, learning rate 5e-4, 8 epochs, batch size 64, at most 256 tokens. DistilBERT: learning rate 3e-5, 2 epochs, batch size 32, mixed precision.

## Experimental protocol

- The 25,000 official training reviews are split 90/10 (stratified) into 22,500 training and 2,500 validation reviews.
- Epochs, truncation, regularisation and ablations are decided on the validation set. The test set is evaluated once per final model.
- With 2,500 validation reviews the standard error of an accuracy is about 0.6 percentage points, so single runs cannot resolve small differences. Every comparison of the from-scratch model therefore uses three seeds.

## Reproduce

**Colab (recommended):** click the badge, select *Runtime → Change runtime type → T4 GPU*, and run all cells. The last cell saves `results.json`, `results.md` and all figures to `assets/`.

**Local:**

```bash
pip install -r requirements.txt
jupyter notebook transformer_vs_distilbert_imdb.ipynb
```

A GPU is needed for DistilBERT. `QUICK_RUN = True` gives a fast debugging run on a small subset (its numbers are not meaningful); `RUN_ABLATIONS` and `RUN_DISTILBERT_HEADTAIL` switch the slowest sections off.

## Repository contents

```
transformer_vs_distilbert_imdb.ipynb   full experiment: data, models, training, diagnosis, evaluation, ablations
requirements.txt
assets/                                figures and results written by the notebook
```

## Limitations

- DistilBERT uses one standard configuration and a single seed per truncation strategy.
- Results vary slightly between runs even with fixed seeds (GPU nondeterminism): an earlier full run of the same notebook gave 86.4% for the from-scratch model.
- Only a handful of configurations were compared on a 2,500-review validation set, so differences below about one percentage point are not resolved.
- The TF-IDF baseline's regularisation strength was chosen from three values (1, 4, 16) and the best one lies at the edge of that grid; its validation accuracy was already flattening (89.7% to 89.8%), so little is likely to be gained, but it is not fully tuned.
- Both Transformers read at most 256 tokens; long reviews remain harder than short ones.
- One dataset and a binary task; results may not transfer to other domains.
- Attention heat maps are illustrative, not a faithful explanation of the model.
- The remaining gap between the small model and DistilBERT is presumably due to pretraining; masked-language-model pretraining of the small model was not tried.

## Background and references

The from-scratch encoder started as a coursework exercise (Generative AI, Kiel University, 2026). The data protocol, baselines, DistilBERT comparison, overfitting diagnosis, multi-seed evaluation, ablations and analysis were added on top.

- Vaswani et al., *Attention Is All You Need* (2017)
- Sanh et al., *DistilBERT, a distilled version of BERT* (2019)
- Sun et al., *How to Fine-Tune BERT for Text Classification?* (2019)
- Maas et al., *Learning Word Vectors for Sentiment Analysis* (2011), IMDB dataset
