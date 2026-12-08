# UNSW-NB15 (partitioned set)

Source: the official partitioned CSVs of UNSW-NB15 (Moustafa & Slay, 2015),
obtained from two independent public mirrors on Hugging Face
(`Mireu-Lab/UNSW-NB15`, `Mouwiya/UNSW-NB15`). Both mirrors serve a
byte-identical copy of the 175,341-record file.

| File here | Official file name | Records | Normal / attack | SHA-256 |
|---|---|---|---|---|
| `UNSW_NB15_train_175341.csv` | `UNSW_NB15_testing-set.csv` | 175,341 | 56,000 / 119,341 | `bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa` |
| `UNSW_NB15_test_82332.csv` | `UNSW_NB15_training-set.csv` | 82,332 | 37,000 / 45,332 | `734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559` |
| `NUSW-NB15_features.csv` | same | 49 feature descriptions | | `c55f19cceebb6360dc50f44f8a5f246ccefbcf8a6c604ac1ad46e643869cafce` |

The official release swaps the two file names. The record and class counts
above match the published partition (175,341 training and 82,332 testing
records), so the files are stored here under their correct roles.

Official download page: https://research.unsw.edu.au/projects/unsw-nb15-dataset
