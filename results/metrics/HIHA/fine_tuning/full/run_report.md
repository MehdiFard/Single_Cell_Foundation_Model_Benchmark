# HIHA supervised scGPT fine-tuning

HIHA AIFI_L3 has 71 labels. The first 10-donor draw contributed 174,141 training cells. The fixed 22 validation donors and 22 test donors contributed 359,183 and 366,958 cells.

Epoch 5 of 5 was selected by validation macro-F1 (0.6763). AdamW updated 50,278,400 encoding parameters and 563,783 classification head parameters, for 50,842,183 trainable parameters in total.

| Representation | Evaluation | Macro-F1 | Accuracy | Balanced accuracy |
|---|---|---:|---:|---:|
| PCA | 512D linear probe | 0.6598 | 75.47% | 73.72% |
| Frozen scGPT | 512D linear probe | 0.6089 | 71.04% | 69.41% |
| Fine-tuned scGPT | 512D linear probe | 0.7123 | 79.88% | 76.59% |
| Fine-tuned head | End-to-end head | 0.6921 | 75.37% | 78.63% |

The token cache uses backed raw counts, 51 per-cell bins, the original checkpoint vocabulary, and an input limit of 1,200 tokens including CLS. Gene sampling is seeded and fixed across training epochs. The frozen comparator uses previously saved embeddings with its own seeded token draws. The fine-tuned probe uses unit-normalized 512-dimensional CLS embeddings, consistent with the frozen representation. Probe scaling and training use the training cells. Validation macro-F1 selects regularization.

The training seed was 2026. The run used NVIDIA A100-SXM4-80GB, torch.bfloat16, scGPT 0.2.4, PyTorch 2.3.0+cu121, and scikit-learn 1.4.2. This is a single-draw, single-checkpoint demonstration. 

[Epoch scores](epoch_history.csv) · [Runtime and memory](runtime_and_memory.csv) · [Per-class scores](per_class_scores.csv) · [Configuration and software](training_configuration.json)
