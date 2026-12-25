# OEPP data

The JSON files in this directory contain the Base train/validation/test splits,
the Novel test split, action vocabularies, event metadata, and frozen S3D and
VideoCLIP action-text embeddings. Split I is the default. Split II uses the
alternate Base/Novel event assignment and its own Base validation partition.
The action-text JSON files are not per-video visual features.

## Download and verify

Run from the code repository root. Before downloading, accept the terms on the
[dataset page](https://huggingface.co/datasets/zhongyangchuwu/OEPP-Dataset) and
sign in to the CLI with the same account. For repeatable results, add
`--revision` with the dataset revision used for the run.

```bash
python -m pip install huggingface_hub
hf auth login
hf download zhongyangchuwu/OEPP-Dataset --repo-type dataset --local-dir oepp-download
(cd oepp-download && sha256sum -c SHA256SUMS.txt)
```

Continue after the checksums pass. From the repository root, extract the bundles
needed for a run:

```bash
# Precomputed visual features (VideoCLIP and S3D)
tar -xf oepp-download/oepp_features.tar -C data
tar -xf oepp-download/oepp_s3d_features.tar -C data

# Embedding diagnostics (Appendix G)
tar -xf oepp-download/oepp_embedding_diagnostics.tar -C data

# Source videos (only needed to extract Table V endpoint frames)
mkdir -p data/videos
cat oepp-download/oepp_videos.tar.part_* | tar -xf - -C data/videos
```

Each full video part is 5 GB (decimal). Concatenate the numbered parts in order;
they are slices of one uncompressed tar, not independent archives. Baseline
training does not need the raw videos if the appropriate visual features are
available. Check the dataset card for included feature families and coverage.

```text
data/
├── *.json                           # tracked split metadata and action-text embeddings
├── videos/{COIN,CrossTask}/          # source dataset hierarchy, with MP4 files
├── features/
│   ├── videoclip/                   # COIN_<video_id>.npy, CrossTask_<video_id>.npy
│   └── s3d/                         # COIN and CrossTask S3D feature files
├── mllm/
│   ├── manifests/{t3,t4}.jsonl       # frozen label and endpoint manifests, no predictions
│   └── frames/                      # verified endpoint JPEGs, named by SHA-256
└── embedding_diagnostics/
    └── {t3,t4}/{transformer,mlp,pdpp}/   # embeddings or per-step diagnostic tables
```

VideoCLIP files are loaded from `<dataset>_<video_id>.npy` in
`data/features/videoclip` by default; override that directory with
`OEPP_VIDEOCLIP_ROOT`. S3D files use
`<task_name>_<task_id_old>_<video_id>.npy` for COIN and
`<task_id_old>_<video_id>.npy` for CrossTask. Both default to
`data/features/s3d`; override COIN and CrossTask separately with
`OEPP_COIN_S3D_ROOT` and `OEPP_CROSSTASK_S3D_ROOT`. The official S3D files are
pickled dictionaries containing a `frames_features` array of shape
`[frames, 512]`. Baseline runs require one visual feature array per video in
the selected split.

## Prepare Table V frames

Extract the source videos as shown above, then run from the code repository root:

```bash
python -m pip install 'opencv-python-headless>=4.8,<4.12' Pillow
python -m mllm.extract_frames --videos data/videos --output data/mllm
```

The extractor uses the annotated timestamps in
[`mllm/windows.json`](../mllm/windows.json) for all 4,943 windows. Each window
has three start and three goal images, one second apart within each endpoint.
Timestamps past the end of a clip are clamped to its duration. Images are stored
as JPEGs with a 512-pixel longest side. The extractor creates `data/mllm` only
after all windows have been processed. JPEG bytes can vary with the source
video, decoder, and encoder.

## Prepare embedding diagnostics

For measured embedding diagnostics, each run directory needs either
`raw/{base,novel,candidate}_embeddings.npz` or
`{base,novel}_metrics_per_window_step.csv`. The split NPZs contain
`pred_embeddings`, `gt_embeddings`, and `gt_labels`; the candidate NPZ contains
`base_embeddings` and `novel_embeddings`. The CSV alternative uses `sample_id`,
`step_index` (zero-based), `cosine`, `mse`, `candidate_margin`, and `correct`
(0 or 1). The paper-reference plot does not require these assets and is not a
recomputation from step-level data.

The [MIT license](../LICENSE) applies to the software, not to these archives.
See `DATA_LICENSE.txt` and the dataset card for academic-use terms and the
original [COIN](https://coin-dataset.github.io/) and
[CrossTask](https://github.com/DmZhukov/CrossTask) conditions. If a Zenodo mirror
is available, use the checksums associated with that same dataset release.
