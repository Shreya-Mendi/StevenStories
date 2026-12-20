Shotcheck, test split (held-out trailer films): 514 frames. 5-class and 3-class (close / medium / wide).

| Model | Macro-F1 (5) | Accuracy (5) | Macro-F1 (3) | Params | ms / image | Code |
|---|---|---|---|---|---|---|
| Naive: class-prior random | 0.198 | 0.198 | 0.331 | 5 | 0.001 | 7d650e4d |
| Classical: HOG + HSV + LinearSVC | 0.507 | 0.500 | 0.614 | 12241 | 42.793 | 64956d64 |
| ResNet-50, frozen backbone | 0.831 | 0.831 | 0.902 | 23518277 | 6.657 | aa5be20b |
| ResNet-50, partial fine-tune | 0.837 | 0.835 | 0.897 | 23518277 | 6.781 | aa5be20b |
| ResNet-50, full fine-tune | 0.857 | 0.856 | 0.915 | 23518277 | 6.783 | aa5be20b |
| Reference: Qwen3-VL-8B zero-shot | 0.500 | 0.541 | 0.697 | 8767123696 | 313.172 | ee769071 |
| Reference: ShotVL-7B | 0.548 | 0.564 | 0.730 | 8292166656 | 439.123 | ee769071 |
