Breakdown, test split: 196 films, 262,827 units, 30,328 scenes, 1,256 shot-labeled units. Boundary F1 exact and within 1 unit; labels are macro-F1.

| Model | Boundary F1 | Boundary F1 (+-1) | INT/EXT | DAY/NIGHT | Shot | Code |
|---|---|---|---|---|---|---|
| Naive: cue words | 0.019 | 0.021 | 0.254 | 0.367 | 0.299 | a59044e1 |
| Naive: action after dialogue | 0.174 | 0.369 | 0.254 | 0.367 | 0.299 | a59044e1 |
| Classical: TF-IDF + LogReg + cohesion | 0.819 | 0.823 | 0.582 | 0.659 | 0.497 | c2f9c3c1 |
| Classical, text-only ablation | 0.721 | 0.735 | 0.582 | 0.659 | 0.497 | c2f9c3c1 |
| Deep learning: ModernBERT multitask | 0.886 | 0.889 | 0.602 | 0.733 | 0.497 | 09e79e34 |
