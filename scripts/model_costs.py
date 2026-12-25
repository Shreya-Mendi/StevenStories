"""
What each selected model costs to run: parameters and FLOPs (CV II asks for both next to accuracy).

Counted with torch's own FlopCounterMode on the real model classes with random weights: FLOPs depend on shapes,
not on what was learned, so nothing is downloaded or loaded. PyTorch counts a multiply-add as 2 FLOPs, so ResNet-50 at 224 x 224 reads
~8.2 G here where papers that count multiply-adds print ~4.1 G. Speed is not measured here; the shotcheck
results files already hold milliseconds per image on the A100.

    python -m scripts.model_costs     -> data/outputs/model_costs.json   (Mac, seconds)
"""

import torch
from torch.utils.flop_counter import FlopCounterMode

from src.almighty.runlog import save_results


def _count(model: torch.nn.Module, **inputs) -> dict:
    model.eval()
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        model(**inputs) if "x" not in inputs else model(inputs["x"])
    return {"params": sum(p.numel() for p in model.parameters()), "flops": counter.get_total_flops()}


def shotcheck() -> dict:
    """One frame through the shot-size grader, at the size it is graded at and at ImageNet's size for reference."""
    from scripts.shotcheck.train_deep_learning import TrainConfig, build_model
    h, w = TrainConfig().image_size
    net = build_model("full", pretrained=False)
    out = _count(net, x=torch.zeros(1, 3, h, w)) | {"input": f"1 frame, {h} x {w}"}
    return out | {"flops_at_224": _count(net, x=torch.zeros(1, 3, 224, 224))["flops"]}


def breakdown() -> dict:
    """One full window of screenplay lines through ModernBERT-base and the four heads."""
    from transformers import ModernBertConfig, ModernBertModel

    from scripts.breakdown.train_deep_learning import BreakdownTagger, Config
    cfg = Config()
    shape = ModernBertConfig(attn_implementation="sdpa")  # the class defaults are ModernBERT-base's own sizes
    units = 16
    net = BreakdownTagger(ModernBertModel(shape), shape.hidden_size)
    out = _count(net, input_ids=torch.zeros(1, cfg.max_len, dtype=torch.long),
                 attention_mask=torch.ones(1, cfg.max_len, dtype=torch.long),
                 m_batch=torch.zeros(units, dtype=torch.long), m_pos=torch.arange(units))
    return out | {"input": f"1 window, {cfg.max_len} tokens"}


def main() -> None:
    metrics = {"shotcheck_resnet50": shotcheck(), "breakdown_modernbert": breakdown()}
    path = save_results("model_costs", stage="all", model="selected deep models", split="none", n={}, metrics=metrics,
                        config={"torch": torch.__version__, "flops": "a multiply-add counts as 2"},
                        code_files=["scripts/model_costs.py", "scripts/shotcheck/train_deep_learning.py",
                                    "scripts/breakdown/train_deep_learning.py"])
    for name, m in metrics.items():
        print(f"{name}: {m['params']:,} parameters, {m['flops'] / 1e9:.1f} GFLOPs for {m['input']}")
    print("->", path)


if __name__ == "__main__":
    main()
