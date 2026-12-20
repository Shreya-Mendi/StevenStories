Shotcheck, shotbench split (ShotBench expert-labeled frames): 477 frames. 5-class and 3-class (close / medium / wide).

| Model | Macro-F1 (5) | Accuracy (5) | Macro-F1 (3) | Params | ms / image | Code |
|---|---|---|---|---|---|---|
| Naive: class-prior random | 0.193 | 0.197 | 0.308 | 5 | 0.001 | 7d650e4d |
| Classical: HOG + HSV + LinearSVC | 0.312 | 0.321 | 0.486 | 12241 | 54.445 | 64956d64 |
| ResNet-50, frozen backbone | 0.497 | 0.501 | 0.728 | 23518277 | 6.754 | aa5be20b |
| ResNet-50, partial fine-tune | 0.539 | 0.545 | 0.760 | 23518277 | 6.732 | aa5be20b |
| ResNet-50, full fine-tune | 0.558 | 0.564 | 0.787 | 23518277 | 6.639 | aa5be20b |
| Reference: Qwen3-VL-8B zero-shot | 0.426 | 0.560 | 0.551 | 8767123696 | 204.326 | ee769071 |
| Reference: ShotVL-7B | 0.711 | 0.728 | 0.784 | 8292166656 | 472.543 | ee769071 |
