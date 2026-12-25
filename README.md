# Open-Event Procedure Planning in Instructional Videos

Yilu Wu, Hanlin Wang, Jiarui Han, Jing Wang, Chenhui Zhu, and Limin Wang

Open-event procedure planning (OEPP) asks a planner to infer an ordered sequence
of actions from start and goal observations. The planner learns from **Base**
events and is evaluated on both Base events and previously unseen **Novel** events.
The benchmark draws on instructional videos from COIN and CrossTask.

![A planner trained on car-key battery replacement transfers the procedure to a TV remote.](img/intro-sample.png)

## Install and get the data

From the repository root, create an environment with Python 3.12 and install
the core requirements. Use a CUDA-enabled PyTorch build for GPU training.
Before downloading, accept the terms on the [dataset page](https://huggingface.co/datasets/zhongyangchuwu/OEPP-Dataset) and sign in to the CLI with the same account.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install huggingface_hub
hf auth login
hf download zhongyangchuwu/OEPP-Dataset --repo-type dataset --local-dir oepp-download
(cd oepp-download && sha256sum -c SHA256SUMS.txt)
```

Once all checksums pass, extract the precomputed features for baseline runs:

```bash
tar -xf oepp-download/oepp_features.tar -C data
```

The [data guide](data/README.md) covers the other bundles and the expected paths.

## Train and evaluate the baselines

These commands use a CUDA GPU, VideoCLIP features, and Split I. For Split II,
pass `--split 2` to the training command and use a different output directory.
In `train.py`, `--split` overrides the YAML value.

```bash
python train.py --config MLP_config.yaml --output-dir results/mlp
python train.py --config attention_config.yaml --output-dir results/transformer
python eval.py --config results/mlp/config.yaml
python eval.py --config results/transformer/config.yaml
```

Train PDPP* on a CUDA GPU and evaluate the saved checkpoint separately:

```bash
CUDA_VISIBLE_DEVICES=0 python pdpp_train.py --multiprocessing-distributed \
  --evaluate --split 1 --horizon 3 --checkpoint_dir pdpp-t3 \
  --epochs 200 --batch_size 32 --batch_size_val 32 --num_thread_reader 0 \
  --para_ce 1.0 --para_mse 0.2 --seed 42
CUDA_VISIBLE_DEVICES=0 python pdpp_train.py --eval-only \
  --split 1 --horizon 3 --checkpoint_dir pdpp-t3 \
  --batch_size_val 32 --num_thread_reader 0 --seed 42
```

See the [data guide](data/README.md#download-and-verify) for feature paths and
`--help` for run settings. When changing the horizon, use a new output directory
and evaluate with the corresponding checkpoint and config.

## Evaluate multimodal language models

Follow the [data guide](data/README.md#prepare-table-v-frames) to prepare the six
endpoint images for each Table V window. Set the provider's environment variable
using [`.env.example`](.env.example) as a reference; the scripts do not load a
`.env` file. The examples use OpenRouter; `openai` and `gemini` are also available.

| File | Paper setting |
|---|---|
| [`appendix_e.json`](mllm/prompts/appendix_e.json) | Appendix E's GPT prompt and example response; reference only. |
| [`table_v.json`](mllm/prompts/table_v.json) | Table V, six-image Base evaluation, separate action pool. |
| [`table_v_novel.json`](mllm/prompts/table_v_novel.json) | Table V, six-image Novel evaluation, separate action pool. |
| [`paired.json`](mllm/prompts/paired.json) | Section V-C candidate-pool comparison; same prompt for both pool settings. |
| [`pools.json`](mllm/prompts/pools.json) | Ordered action lists for Table V and the Section V-C separate/161-action comparison. |

```bash
VISION_MODEL='qwen/qwen3.5-397b-a17b'
MANIFEST=data/mllm/manifests/t3.jsonl

# Table V: original prompt and separate Base and Novel action pools.
python -m mllm.eval_mllm --manifest "$MANIFEST" --frames-root data/mllm \
  --protocol table-v --pool-mode separate --provider openrouter --model "$VISION_MODEL" \
  --output outputs/table-v-t3.jsonl
python -m mllm.score --manifest "$MANIFEST" --protocol table-v --pool-mode separate \
  --predictions outputs/table-v-t3.jsonl

# Paired comparison: the only change between arms is the candidate pool.
for pool in separate union; do
    python -m mllm.eval_mllm --manifest "$MANIFEST" --frames-root data/mllm \
      --protocol paired --pool-mode "$pool" --provider openrouter \
      --model qwen/qwen3.5-397b-a17b --openrouter-route deepinfra/fp8 \
      --disable-reasoning --temperature 0 --max-tokens 4096 \
      --output "outputs/paired-t3-$pool.jsonl"
    python -m mllm.score --manifest "$MANIFEST" --protocol paired --pool-mode "$pool" \
      --predictions "outputs/paired-t3-$pool.jsonl"
done
```

Repeat with the `t4.jsonl` manifest and distinct output filenames for four actions.
The paired protocol uses the same example-free prompt and the same three images
at each endpoint in both arms. `separate` uses the 122-action Base and 55-action
Novel pools; `union` presents all 161 actions to both partitions. The example
pins the OpenRouter route used in the paper. If that route is unavailable,
omit `--openrouter-route deepinfra/fp8` in both runs to use the default routing;
results may differ. The scoring script reports Success Rate (SR), positional
accuracy (Acc), and mean set intersection-over-union (mIoU).
Use `--strict-pool` to assign zero to windows containing any out-of-pool action.

## Reproduce the embedding diagnostics (Appendix G)

Extract `oepp_embedding_diagnostics.tar`, or supply raw embeddings or per-step
CSV tables with the [documented layout](data/README.md):

```bash
python analysis/embedding_diag.py --input-root data/embedding_diagnostics \
  --output-dir outputs/embedding_diagnostics --horizons 3
```

The script reports cosine similarity and mean squared error against the aligned
ground-truth action embedding. Candidate margin is the ground-truth cosine
score minus the highest incorrect candidate score; top-1 accuracy measures the
share of steps assigned the right action. Results are grouped by horizon,
model (Transformer, MLP, PDPP*), and Base/Novel partition. Include `4` in
`--horizons` if the corresponding per-step inputs are available.

To plot the paper's rounded cosine similarity and MSE values for both horizons
without any embedding files, run:

```bash
python analysis/embedding_diag.py --reference-only --output-dir outputs/embedding_reference
```

## Acknowledgments and license

We thank the [COIN](https://coin-dataset.github.io/) and
[CrossTask](https://github.com/DmZhukov/CrossTask) authors for releasing their
benchmarks, and the [P3IV](https://github.com/JoeHEZHAO/procedure-planing) and
[PDPP](https://github.com/MCG-NJU/PDPP) authors for their baseline work. The code
is licensed under the [MIT License](LICENSE). Dataset assets are for academic
research only and are subject to the original rights holders' terms.

## Citation

```bibtex
@unpublished{wu-oepp,
  title   = {Open-Event Procedure Planning in Instructional Videos},
  author  = {Wu, Yilu and Wang, Hanlin and Han, Jiarui and Wang, Jing and Zhu, Chenhui and Wang, Limin},
  note    = {Manuscript}
}
```
