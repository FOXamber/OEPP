"""Build or verify the six-frame cache for the frozen MLLM windows."""

import argparse
import json
import math
import re
from collections import defaultdict
from hashlib import file_digest, sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from ._protocol import SPLITS, read_jsonl

_PLAN = Path(__file__).with_name("windows.json")
_DATASETS = ("COIN", "CrossTask")
_HORIZONS = (3, 4)
_ROLES = (("start_seconds", "start_images"), ("end_seconds", "end_images"))
_LABEL_FIELDS = ("split", "T", "gt_actions")
_MANIFEST_FIELDS = {"sample_id", *_LABEL_FIELDS, *(field for _, field in _ROLES)}
_FRAME_PATH = re.compile(r"frames/([0-9a-f]{64})\.jpg")


def _load_plan(path):
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: expected a nonempty list of windows")
    windows = {}
    for number, row in enumerate(rows, 1):
        where = f"{path}: window {number}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: expected a JSON object")
        for field in ("sample_id", "vid"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{where}: expected a nonempty {field}")
        sample_id = row["sample_id"]
        if sample_id in windows:
            raise ValueError(f"{where}: duplicate sample_id {sample_id!r}")
        horizon = row.get("T")
        if type(horizon) is not int or horizon not in _HORIZONS or row.get("split") not in SPLITS:
            raise ValueError(f"{where}: invalid T or split")
        if row.get("dataset") not in _DATASETS:
            raise ValueError(f"{where}: expected dataset COIN or CrossTask")
        actions = row.get("gt_actions")
        if not isinstance(actions, list) or len(actions) != horizon or any(
            not isinstance(action, str) or not action.strip() for action in actions
        ):
            raise ValueError(f"{where}: expected T ground-truth action names")
        for field, _ in _ROLES:
            times = row.get(field)
            if not isinstance(times, list) or len(times) != 3 or any(
                type(value) not in (int, float) or not 0 <= value < math.inf for value in times
            ):
                raise ValueError(f"{where}: expected three finite nonnegative {field}")
        windows[sample_id] = row
    return windows


def _index_videos(root, required):
    by_dataset = defaultdict(set)
    for dataset, vid in required:
        by_dataset[dataset].add(vid)
    videos = {}
    for dataset, vids in by_dataset.items():
        directory = root / dataset
        if not directory.is_dir():
            raise ValueError(f"expected a source video directory: {directory}")
        missing = set(vids)
        for path in directory.rglob("*.[mM][pP]4"):
            vid = path.stem
            if vid not in vids or not path.is_file():
                continue
            key = (dataset, vid)
            if key in videos:
                raise ValueError(f"duplicate MP4s for {dataset}/{vid}: {videos[key]} and {path}")
            videos[key] = path
            missing.remove(vid)
        if missing:
            first = ", ".join(sorted(missing)[:5])
            raise ValueError(f"{directory}: missing MP4s for {len(missing)} video IDs (first: {first})")
    return videos


def _decode_video(video, times, stage, cv2, Image):
    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open source video: {video}")
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not 1 <= frames < math.inf or not 0 < fps < math.inf:
            raise ValueError(f"{video}: invalid frame count or FPS")
        duration = int(frames) / fps
        paths = {}
        for time in sorted(times):
            # Match the historical decoder, including seeking to duration for late requests.
            seek = min(time, duration)
            name = paths.get(seek)
            if name is None:
                if not capture.set(cv2.CAP_PROP_POS_MSEC, seek * 1000):
                    raise ValueError(f"{video}: cannot seek to {seek} seconds (requested {time})")
                success, frame = capture.read()
                if not success or frame is None:
                    raise ValueError(f"{video}: cannot decode at {seek} seconds (requested {time})")
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                width, height = image.size
                longest = max(width, height)
                if longest != 512:
                    scale = 512 / longest
                    image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
                with BytesIO() as encoded:
                    image.save(encoded, format="JPEG")
                    with encoded.getbuffer() as data:
                        name = f"frames/{sha256(data).hexdigest()}.jpg"
                        destination = stage / name
                        if not destination.exists():
                            destination.write_bytes(data)
                paths[seek] = name
            paths[time] = name
        return paths
    finally:
        capture.release()


def _extract(windows, videos_root, output):
    if output.exists() or output.is_symlink():
        raise ValueError("--output already exists; choose a new cache directory")
    times_by_video = defaultdict(set)
    for row in windows.values():
        times = times_by_video[row["dataset"], row["vid"]]
        for field, _ in _ROLES:
            times.update(row[field])
    videos = _index_videos(videos_root, times_by_video)
    try:
        import cv2
        from PIL import Image
    except ImportError as error:
        raise ValueError("install the OpenCV and Pillow dependencies listed in data/README.md") from error

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as temporary:
        stage = Path(temporary)
        (stage / "frames").mkdir()
        (stage / "manifests").mkdir()
        paths_by_video = {
            key: _decode_video(video, times_by_video[key], stage, cv2, Image)
            for key, video in videos.items()
        }
        for horizon in _HORIZONS:
            with (stage / f"manifests/t{horizon}.jsonl").open("w", encoding="utf-8") as stream:
                for row in windows.values():
                    if row["T"] != horizon:
                        continue
                    paths = paths_by_video[row["dataset"], row["vid"]]
                    sample = {field: row[field] for field in ("sample_id", *_LABEL_FIELDS)}
                    for times, images in _ROLES:
                        sample[images] = [paths[time] for time in row[times]]
                    stream.write(json.dumps(sample, ensure_ascii=False) + "\n")
        if output.exists() or output.is_symlink():
            raise ValueError("--output already exists; choose a new cache directory")
        stage.rename(output)


def _verify(windows, output):
    for directory in (output, output / "manifests", output / "frames"):
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError(f"expected a non-symlink cache directory: {directory}")

    members = []
    frames = {}
    for horizon in _HORIZONS:
        manifest = f"manifests/t{horizon}.jsonl"
        path = output / manifest
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular manifest file: {path}")
        members.append(manifest)
        remaining = {sample_id for sample_id, row in windows.items() if row["T"] == horizon}
        for sample in read_jsonl(path):
            sample_id = sample["sample_id"]
            if sample.keys() != _MANIFEST_FIELDS:
                raise ValueError(f"{path}: unexpected manifest fields for {sample_id!r}")
            if sample_id not in remaining:
                raise ValueError(f"{path}: unexpected sample_id {sample_id!r}")
            remaining.remove(sample_id)
            row = windows[sample_id]
            if type(sample["T"]) is not int or any(sample[field] != row[field] for field in _LABEL_FIELDS):
                raise ValueError(f"{path}: wrong split, T, or gt_actions for {sample_id!r}")
            for _, field in _ROLES:
                names = sample[field]
                if not isinstance(names, list) or len(names) != 3:
                    raise ValueError(f"{path}: expected three {field} for {sample_id!r}")
                for name in names:
                    match = _FRAME_PATH.fullmatch(name) if isinstance(name, str) else None
                    if not match:
                        raise ValueError(f"{path}: invalid frame path for {sample_id!r}: {name!r}")
                    frames[name] = match[1]
        if remaining:
            raise ValueError(f"{path}: missing {len(remaining)} windows (first: {min(remaining)!r})")

    for name in sorted(frames):
        path = output / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"expected a regular frame file: {path}")
        with path.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != frames[name]:
                raise ValueError(f"frame SHA-256 mismatch: {path}")
        members.append(name)
    return members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos", type=Path, default=Path("data/videos"),
                        help="Source root containing COIN/ and CrossTask/ (default: data/videos)")
    parser.add_argument("--output", type=Path, default=Path("data/mllm"),
                        help="Cache directory; must be new for extraction (default: data/mllm)")
    parser.add_argument("--plan", type=Path, default=_PLAN,
                        help="Window plan JSON (default: packaged mllm/windows.json)")
    parser.add_argument("--verify-only", action="store_true", help="Check the cache without decoder dependencies")
    parser.add_argument("--list-files", action="store_true",
                        help="With --verify-only, print only the verified relative archive member paths")
    args = parser.parse_args()
    if args.list_files and not args.verify_only:
        parser.error("--list-files requires --verify-only")
    try:
        windows = _load_plan(args.plan)
        if args.verify_only:
            members = _verify(windows, args.output)
            if args.list_files:
                print("\n".join(members))
            else:
                print(f"Verified {len(windows)} windows in {args.output}")
        else:
            _extract(windows, args.videos, args.output)
            print(f"Extracted {len(windows)} windows to {args.output}")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
