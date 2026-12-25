"""Score prediction JSONL against every row of the evaluation manifest."""

import argparse
import json
from pathlib import Path

from ._protocol import (
    SPLITS,
    action_key,
    load_manifest,
    load_pools,
    protocol_arguments,
    read_jsonl,
    validate_protocol,
)


def _metric(actions, truth, allowed):
    # The operational scorer rejects unequal horizons before comparing positions.
    if (not isinstance(actions, list) or len(actions) != len(truth)
            or not all(isinstance(action, str) and action.strip() for action in actions)):
        return None
    prediction = [action_key(action) for action in actions]
    if allowed is not None and not all(action in allowed for action in prediction):
        return None
    target = [action_key(action) for action in truth]
    correct = sum(a == b for a, b in zip(prediction, target, strict=True))
    predicted_set, target_set = set(prediction), set(target)
    return (
        prediction == target,
        correct / len(target),
        len(predicted_set & target_set) / len(predicted_set | target_set),
    )


def _score(args):
    samples = load_manifest(args.manifest)
    predictions = {row["sample_id"]: row for row in read_jsonl(args.predictions)}
    extra = predictions.keys() - {row["sample_id"] for row in samples}
    if extra:
        raise ValueError(f"Predictions contain {len(extra)} sample IDs not present in the manifest")

    allowed = {}
    if args.strict_pool:
        allowed = {
            key: {action_key(name) for name in pool}
            for key, pool in load_pools(args.protocol, args.pool_mode, samples).items()
        }
    totals = {
        group: {"samples": 0, "missing_predictions": 0, "invalid_predictions": 0,
                "SR": 0.0, "Acc": 0.0, "mIoU": 0.0}
        for group in (*SPLITS, "overall")
    }
    for sample in samples:
        split = sample["split"]
        row = predictions.get(sample["sample_id"])
        metrics = None if row is None else _metric(
            row.get("action_texts"), sample["gt_actions"], allowed.get((sample["T"], split))
        )
        for group in (totals[split], totals["overall"]):
            group["samples"] += 1
            if row is None:
                group["missing_predictions"] += 1
            elif metrics is None:
                group["invalid_predictions"] += 1
            else:
                sr, acc, iou = metrics
                group["SR"] += sr
                group["Acc"] += acc
                group["mIoU"] += iou
    for group in totals.values():
        if group["samples"]:
            for name in ("SR", "Acc", "mIoU"):
                group[name] = 100 * group[name] / group["samples"]
    return {
        "protocol": args.protocol,
        "pool_mode": args.pool_mode,
        "strict_pool": args.strict_pool,
        "by_split": {split: totals[split] for split in SPLITS},
        "overall": totals["overall"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    protocol_arguments(parser)
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL with sample_id and action_texts")
    parser.add_argument("--strict-pool", action="store_true", help="Score out-of-pool sequences as zero")
    args = parser.parse_args()
    validate_protocol(parser, args)
    try:
        print(json.dumps(_score(args), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
