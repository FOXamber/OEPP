"""Recompute Appendix G embedding diagnostics from window-step exports."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

HORIZONS = (3, 4)
MODELS = {"transformer": "Transformer", "mlp": "MLP", "pdpp": "PDPP*"}
SPLITS = {"base": ("Base", "#22638A"), "novel": ("Novel", "#BA6239")}
METRICS = ("cosine", "mse", "candidate_margin", "top1")
ALIGNMENT_PANELS = (("cosine", "Cosine similarity", ".3f"), ("mse", "MSE", ".4f"))
DECODING_PANELS = (
    ("candidate_margin", "Candidate margin", ".3f"),
    ("top1", "Per-step top-1 accuracy (%)", ".2f"),
)


def _read_npz(path, *keys):
    try:
        with np.load(path, allow_pickle=False) as archive:
            return tuple(archive[key] for key in keys)
    except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _normalize(vectors):
    if not np.isfinite(vectors).all():
        raise ValueError("embeddings must be finite")
    # Match the cosine scorer's minimum norm, including its zero-vector behavior.
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, 1e-8)


def _raw_totals(path, candidate_path, split, horizon):
    pred, gt, labels = _read_npz(path, "pred_embeddings", "gt_embeddings", "gt_labels")
    (candidates,) = _read_npz(candidate_path, f"{split}_embeddings")
    if pred.ndim != 3 or pred.shape[1] != horizon or gt.shape != pred.shape:
        raise ValueError(f"{path}: predicted and ground-truth shapes must match [N, {horizon}, D]")
    windows, _, width = pred.shape
    if not windows or not width:
        raise ValueError(f"{path}: expected nonempty windows and embeddings")
    if candidates.ndim != 2 or candidates.shape[1] != width or len(candidates) < 2:
        raise ValueError(f"{candidate_path}: {split} needs at least two candidates of width {width}")
    if any(array.dtype.kind not in "fiu" for array in (pred, gt, candidates)):
        raise ValueError("embeddings must be real numeric arrays")
    if labels.shape != pred.shape[:2] or labels.dtype.kind not in "iu":
        raise ValueError(f"{path}: gt_labels must be an integer array of shape [N, {horizon}]")
    if labels.min() < 0 or labels.max() >= len(candidates):
        raise ValueError(f"{path}: gt_labels contains an index outside the {split} candidate pool")

    candidate_unit_t = _normalize(candidates.astype(np.float64, copy=False)).T
    totals = np.zeros((horizon, len(METRICS)))
    for start in range(0, windows, 128):
        batch = slice(start, start + 128)
        pred_batch = pred[batch].astype(np.float64, copy=False)
        gt_batch = gt[batch].astype(np.float64, copy=False)
        pred_unit = _normalize(pred_batch)
        gt_unit = _normalize(gt_batch)
        totals[:, 0] += np.einsum("ntd,ntd->t", pred_unit, gt_unit)
        error = pred_batch - gt_batch
        np.square(error, out=error)
        totals[:, 1] += error.mean(axis=-1).sum(axis=0)

        scores = np.matmul(pred_unit.reshape(-1, width), candidate_unit_t)
        gt_index = labels[batch].ravel()
        row_index = np.arange(gt_index.size)
        correct = scores.argmax(axis=1) == gt_index  # Equal scores select the first candidate.
        gt_scores = scores[row_index, gt_index]
        scores[row_index, gt_index] = -np.inf
        margin = gt_scores - scores.max(axis=1)
        totals[:, 2] += margin.reshape(-1, horizon).sum(axis=0)
        totals[:, 3] += correct.reshape(-1, horizon).sum(axis=0)
    if not np.isfinite(totals).all():
        raise ValueError(f"{path}: non-finite metric; check embedding scale")
    return windows, totals


def _csv_totals(path, split, horizon):
    columns = ("sample_id", "step_index", "cosine", "mse", "candidate_margin", "correct")
    seen = {}
    totals = np.zeros((horizon, len(METRICS)))
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle, strict=True)
        missing = set(columns).difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing CSV columns: {', '.join(sorted(missing))}")
        for row in reader:
            location = f"{path}:{reader.line_num}"
            try:
                sample = row["sample_id"]
                step = int(row["step_index"])
                values = tuple(float(row[key]) for key in columns[2:])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{location}: invalid step or metric") from exc
            if not sample or not sample.strip() or not 0 <= step < horizon:
                raise ValueError(f"{location}: expected a sample_id and step_index in [0, {horizon})")
            if row.get("split", split) != split:
                raise ValueError(f"{location}: expected split {split}")
            cosine, mse, margin, correct = values
            if not (
                all(map(math.isfinite, values))
                and abs(cosine) <= 1 + 1e-6
                and mse >= 0
                and abs(margin) <= 2 + 1e-6
                and correct in (0, 1)
            ):
                raise ValueError(f"{location}: out-of-range or non-finite metric")
            bit = 1 << step
            previous = seen.get(sample, 0)
            if previous & bit:
                raise ValueError(f"{location}: duplicate window-step")
            seen[sample] = previous | bit
            totals[step] += values
    if not seen or any(mask != (1 << horizon) - 1 for mask in seen.values()):
        raise ValueError(f"{path}: expected at least one window and all {horizon} steps per window")
    if not np.isfinite(totals).all():
        raise ValueError(f"{path}: non-finite aggregate; check metric scale")
    return len(seen), totals


def _load_split(root, horizon, model, split, source):
    run = root / f"t{horizon}" / model
    raw = run / "raw" / f"{split}_embeddings.npz"
    candidates = run / "raw" / "candidate_embeddings.npz"
    table = run / f"{split}_metrics_per_window_step.csv"
    if source != "csv" and raw.is_file() and candidates.is_file():
        return "raw", *_raw_totals(raw, candidates, split, horizon)
    if source != "raw" and table.is_file():
        return "csv", *_csv_totals(table, split, horizon)
    alternatives = []
    if source != "csv":
        alternatives.append(f"{raw} and {candidates}")
    if source != "raw":
        alternatives.append(str(table))
    raise ValueError(
        f"missing T={horizon} {MODELS[model]} {SPLITS[split][0]} input: supply "
        + " or ".join(alternatives)
    )


def _write_metrics(output, data, means):
    fields = ("horizon", "model", "split", "source", "windows", "window_steps")
    with (
        (output / "metrics_overall.csv").open("w", newline="", encoding="utf-8") as overall,
        (output / "metrics_by_step.csv").open("w", newline="", encoding="utf-8") as by_step,
    ):
        aggregate = csv.writer(overall)
        detail = csv.writer(by_step)
        aggregate.writerow((*fields, *METRICS))
        detail.writerow((*fields, "step_index", *METRICS))
        for (horizon, model, split), (source, windows, totals) in data.items():
            row = (horizon, model, split, source, windows)
            values = means[horizon, model, split]
            aggregate.writerow((*row, windows * horizon, *(values[key] for key in METRICS)))
            for step, values in enumerate(totals / windows):
                detail.writerow((*row, windows, step, *values))


def _plot(output, means, horizons, models, figures, *, reference=False):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    positions = np.arange(len(models))
    for filename, panels in figures:
        figure, axes = plt.subplots(
            2, len(horizons), sharey="row", squeeze=False, figsize=(4.4 * len(horizons), 5.8)
        )
        for row, (metric, label, precision) in enumerate(panels):
            for col, horizon in enumerate(horizons):
                axis = axes[row, col]
                for sign, (split, (legend, color)) in zip((-1, 1), SPLITS.items()):
                    scale = 100 if metric == "top1" else 1
                    values = [means[horizon, model, split][metric] * scale for model in models]
                    bars = axis.bar(
                        positions + sign * 0.18, values, width=0.34, label=legend, color=color
                    )
                    axis.bar_label(
                        bars, labels=[format(value, precision) for value in values],
                        fontsize=8, padding=3,
                    )
                axis.set_xticks(positions, [MODELS[model] for model in models])
                axis.margins(y=0.19)
                axis.set_axisbelow(True)
                axis.grid(axis="y", color=".87")
                if row == 0:
                    axis.set_title(f"T = {horizon}")
                if col == 0:
                    axis.set_ylabel(label)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        legend_y = 1.0
        if reference:
            figure.suptitle("Appendix G: published rounded values")
            legend_y = 0.93
        figure.legend(
            handles, labels, loc="upper center", bbox_to_anchor=(0.5, legend_y),
            ncol=2, frameon=False,
        )
        figure.tight_layout(rect=(0, 0, 1, legend_y - 0.08))
        figure.savefig(output / filename, dpi=180)
        plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "For each selected t{3,4}/{transformer,mlp,pdpp}/, provide "
            "raw/{base,novel,candidate}_embeddings.npz or "
            "{base,novel}_metrics_per_window_step.csv. Metrics include padded windows, "
            "as in Appendix G. CSV outputs use zero-based step indices and top-1 fractions."
        ),
    )
    parser.add_argument("--input-root", type=Path, default=Path("data/embedding_diagnostics"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/embedding_diagnostics"))
    parser.add_argument("--horizons", type=int, choices=HORIZONS, nargs="+", default=HORIZONS)
    parser.add_argument("--models", choices=tuple(MODELS), nargs="+", default=tuple(MODELS))
    parser.add_argument(
        "--source", choices=("auto", "raw", "csv"), default="auto",
        help="auto prefers complete raw inputs, then uses the split CSV if available",
    )
    parser.add_argument(
        "--reference-only", action="store_true",
        help="plot the published cosine and MSE means without reading diagnostic inputs or writing metrics",
    )
    args = parser.parse_args()
    horizons = [horizon for horizon in HORIZONS if horizon in args.horizons]
    models = [model for model in MODELS if model in args.models]
    try:
        if args.reference_only:
            with Path(__file__).with_name("appendix_g_reference.json").open(encoding="utf-8") as handle:
                means = {
                    (row["horizon"], row["model"], split): row[split]
                    for row in json.load(handle)["rows"] for split in SPLITS
                }
            args.output_dir.mkdir(parents=True, exist_ok=True)
            _plot(args.output_dir, means, horizons, models,
                  (("embedding_alignment_reference.png", ALIGNMENT_PANELS),), reference=True)
        else:
            data = {
                (horizon, model, split): _load_split(args.input_root, horizon, model, split, args.source)
                for horizon in horizons for model in models for split in SPLITS
            }
            means = {
                key: dict(zip(METRICS, totals.mean(axis=0) / windows))
                for key, (_, windows, totals) in data.items()
            }
            args.output_dir.mkdir(parents=True, exist_ok=True)
            _write_metrics(args.output_dir, data, means)
            _plot(args.output_dir, means, horizons, models, (
                ("embedding_alignment.png", ALIGNMENT_PANELS),
                ("candidate_decoding.png", DECODING_PANELS),
            ))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    if args.reference_only:
        print(f"Wrote published alignment figure to {args.output_dir / 'embedding_alignment_reference.png'}")
    else:
        print(f"Wrote diagnostic metrics and plots to {args.output_dir}")


if __name__ == "__main__":
    main()
