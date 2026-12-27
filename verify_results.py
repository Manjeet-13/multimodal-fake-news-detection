"""Recompute benchmark metrics from aggregate counts using only Python."""
import json
from pathlib import Path


def report():
    data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf8"))
    n = data["split_sizes"]["test"]
    correct = {}
    support = None
    print(f"{'Model':<20} {'Accuracy':>9} {'Macro F1':>9} {'Fake recall':>12}")
    for name, matrix in data["confusion_matrices"].items():
        (a, b), (c, d) = matrix  # true labels in rows, predictions in columns
        if min(a, b, c, d) < 0 or a + b + c + d != n:
            raise ValueError(f"Invalid counts for {name}")
        if support is not None and support != (a + b, c + d):
            raise ValueError("Class counts differ between models")
        support = (a + b, c + d)
        correct[name] = a + d
        macro = (2 * a / (2 * a + b + c) + 2 * d / (2 * d + b + c)) / 2
        print(f"{name:<20} {(a + d) / n:>9.2%} {macro:>9.4f} {a / (a + b):>12.2%}")
    pairs = data["paired_correctness"]
    if (sum(pairs.values()) != n or min(pairs.values()) < 0
            or pairs["both_correct"] + pairs["only_baseline"] != correct["CLIP + RoBERTa"]
            or pairs["both_correct"] + pairs["only_qlora"] != correct["Qwen + QLoRA"]):
        raise ValueError("Paired counts disagree with the matrices")
    gain = pairs["only_qlora"] - pairs["only_baseline"]
    print(f"QLoRA vs baseline: {gain:+d} correct predictions ({100 * gain / n:+.2f} pp)")


if __name__ == "__main__":
    report()
