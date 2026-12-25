"""Shared sample, candidate-pool and numbered-answer conventions."""

import json
import re
from pathlib import Path
from typing import TypeGuard

PROMPTS = Path(__file__).resolve().with_name("prompts")
SPLITS = ("base", "novel")
_NUMBERED_ACTION = re.compile(r"([1-9]\d*)\.\s+(.+?)\s*")


def protocol_arguments(parser):
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--protocol", choices=("table-v", "paired"), default="table-v")
    parser.add_argument("--pool-mode", choices=("separate", "union"), default="separate")


def validate_protocol(parser, args):
    if args.pool_mode == "union" and args.protocol != "paired":
        parser.error("--pool-mode union requires --protocol paired (use paired in both arms)")


def read_jsonl(path):
    seen = set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise ValueError(f"{path}:{number}: invalid JSON") from None
            sample_id = row.get("sample_id") if isinstance(row, dict) else None
            if not isinstance(sample_id, str) or not sample_id.strip():
                raise ValueError(f"{path}:{number}: expected a nonempty string sample_id")
            if sample_id in seen:
                raise ValueError(f"{path}:{number}: duplicate sample_id")
            seen.add(sample_id)
            yield row


def action_key(name):
    return "".join(name.casefold().split())


def _string_list(value: object, length: int) -> TypeGuard[list[str]]:
    return isinstance(value, list) and len(value) == length and all(
        isinstance(item, str) and item.strip() for item in value
    )


def load_manifest(path):
    samples = list(read_jsonl(path))
    if not samples:
        raise ValueError(f"{path}: manifest has no samples")
    for sample in samples:
        horizon = sample.get("T")
        if type(horizon) is not int or horizon not in (3, 4) or sample.get("split") not in SPLITS:
            raise ValueError(f"{path}: invalid T or split for {sample['sample_id']}")
        if not _string_list(sample.get("gt_actions"), horizon):
            raise ValueError(f"{path}: expected T ground-truth action names for {sample['sample_id']}")
        for field in ("start_images", "end_images"):
            paths = sample.get(field)
            if not _string_list(paths, 3) or any(
                not (image := Path(name)).parts or image.is_absolute()
                or ".." in image.parts or "\\" in name or ":" in name or "\0" in name
                for name in paths
            ):
                raise ValueError(f"{path}: expected three relative {field} paths for {sample['sample_id']}")
    return samples


def load_pools(protocol, pool_mode, samples):
    with (PROMPTS / "pools.json").open(encoding="utf-8") as stream:
        pools = json.load(stream)[protocol.replace("-", "_")]
    selected = {}
    for sample in samples:
        horizon, split = sample["T"], sample["split"]
        if (horizon, split) in selected:
            continue
        if protocol == "table-v":
            pool = pools[str(horizon)][split]
        else:
            pool = pools["union" if pool_mode == "union" else split]
        if not isinstance(pool, list) or not pool or not _string_list(pool, len(pool)):
            raise ValueError(f"Invalid candidate pool for {protocol}/{pool_mode}, {split}, T={horizon}")
        selected[horizon, split] = pool
    return selected


def parse_numbered_actions(text, horizon):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) != horizon:
        return None
    actions = []
    for number, line in enumerate(lines, 1):
        match = _NUMBERED_ACTION.fullmatch(line)
        if match is None or match[1] != str(number):
            return None
        actions.append(match[2])
    return actions
