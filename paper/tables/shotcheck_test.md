Shotcheck, test split (held-out trailer films): 514 frames. 5-class and 3-class (close / medium / wide).

| Model | Macro-F1 (5) | Accuracy (5) | Macro-F1 (3) | Params | ms / image | Code |
|---|---|---|---|---|---|---|
| Naive: class-prior random | 0.198 | 0.198 | 0.331 | 5 | 0.001 | 7d650e4d |
| Classical: HOG + HSV + LinearSVC | 0.507 | 0.500 | 0.614 | 12241 | 44.426 | 64956d64 |
