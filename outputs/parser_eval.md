### Dev split (used during parser development)

Criteria: 72 | gold atoms: 71 | exact-criterion accuracy: 1.000 | abstention accuracy (no-rule items): 1.000 (n=5)

| Type | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| age | 10 | 10 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| sex | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| lab | 24 | 24 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| diagnosis | 14 | 14 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| medication | 11 | 11 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| ecog | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| pregnancy | 4 | 4 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| **micro** | 71 | 71 | 0 | 0 | 1.000 | 1.000 | 1.000 |

### Test split (held out, written before evaluation)

Criteria: 52 | gold atoms: 51 | exact-criterion accuracy: 0.981 | abstention accuracy (no-rule items): 1.000 (n=6)

| Type | Support | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| age | 9 | 8 | 0 | 1 | 1.000 | 0.889 | 0.941 |
| sex | 2 | 2 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| lab | 19 | 19 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| diagnosis | 10 | 10 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| medication | 5 | 5 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| ecog | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| pregnancy | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| **micro** | 51 | 50 | 0 | 1 | 1.000 | 0.980 | 0.990 |

Errors:

- missed: `age >= 65 years` in "Age sixty-five or older"
