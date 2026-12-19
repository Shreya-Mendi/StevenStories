Shotcheck, shotbench split (ShotBench expert-labeled frames): 477 frames. 5-class and 3-class (close / medium / wide).

| Model | Macro-F1 (5) | Accuracy (5) | Macro-F1 (3) | Params | ms / image | Code |
|---|---|---|---|---|---|---|
| Naive: class-prior random | 0.193 | 0.197 | 0.308 | 5 | 0.001 | 7d650e4d |
| Classical: HOG + HSV + LinearSVC | 0.312 | 0.321 | 0.486 | 12241 | 57.018 | 64956d64 |
