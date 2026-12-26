## Test results

| Model | Parameters | Test accuracy (%) | F1 (%) | ROC-AUC (%) | Seed std (pp) | Train time (min) | Reviews/s | Device |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.30 M | 90.5 ± 0.4 | 90.5 | 96.6 | - | 0.7 | 1013 | CPU |
| Transformer (from scratch, initial) | 4.24 M | 86.1 ± 0.4 | 85.5 | 94.1 | 0.47 | 2.3 | 5041 | CUDA |
| DistilBERT (first 256 tokens) | 66.96 M | 91.2 ± 0.4 | 91.3 | 97.1 | - | 4.8 | 562 | CUDA |
| DistilBERT (head+tail) | 66.96 M | 93.4 ± 0.3 | 93.4 | 98.2 | - | 4.8 | 522 | CUDA |

## Fix ladder (validation accuracy, mean ± std over seeds)

| rung | val accuracy (%) | min val loss | gain vs previous (pp) |
|---|---|---|---|
| A. initial (8 epochs) | 88.47 ± 0.40 | 0.342 | - |
| B. + 3-epoch schedule | 88.16 ± 0.08 | 0.354 | -0.31 |
| C. + head+tail truncation | 88.45 ± 0.13 | 0.331 | +0.29 |
| D. + stronger regularisation | 88.45 ± 0.23 | 0.308 | -0.00 |

## Overfitting diagnosis of the initial run

| seed | best_val_acc_epoch | min_val_loss_epoch | min_val_loss | final_val_loss | final_train_acc | final_val_acc |
|---|---|---|---|---|---|---|
| 42 | 2 | 2 | 0.325 | 0.634 | 0.988 | 0.878 |
| 43 | 3 | 2 | 0.345 | 0.601 | 0.985 | 0.875 |
| 44 | 3 | 1 | 0.356 | 0.627 | 0.986 | 0.879 |

## Ablations (validation accuracy)

| variant | params | val. accuracy (%) | difference (pp) | verdict |
|---|---|---|---|---|
| final configuration | 4237058 | 88.47 ± 0.40 | - | - |
| no positional encoding | 4237058 | 88.32 ± 0.46 | -0.15 | within noise |
| 1 layer | 4038786 | 88.55 ± 0.06 | +0.08 | within noise |
| 4 layers | 4633602 | 88.36 ± 0.29 | -0.11 | within noise |
| 1 attention head | 4237058 | 88.40 ± 0.14 | -0.07 | within noise |
