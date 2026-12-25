# Open-Event Procedure Planning in Instructional Videos

Yilu Wu<sup>1</sup>, Hanlin Wang<sup>1</sup>, Jiarui Han<sup>1</sup>, Jing Wang<sup>1</sup>, Chenhui Zhu<sup>1</sup>, and Limin Wang<sup>1</sup>

<sup>1</sup>State Key Laboratory of Novel Software Technology, Nanjing University, Nanjing, China

<p align="center">
  <img src="img/intro-sample.png" width="600" alt="Open-Event Procedure Planning overview" />
</p>

## Abstract

Given the current visual observations and the final goals, the traditional procedure planning task in instructional videos requires generating goal-directed plans within a given action space. All previous methods for this task conduct training and inference under the same action space and can only plan for pre-defined events in the training set. In this paper, we argue that such a setting is not applicable for human assistance in real lives and accordingly propose a more general and practical planning paradigm. Specifically, we introduce a new task named Open-Event Procedure Planning (OEPP), which extends the traditional procedure planning to an open-event setting. OEPP aims to investigate whether a planner can transfer the learned planning knowledge to similar events that have not been seen during training. To achieve this, we build a new benchmark called OpenEvent for OEPP based on existing datasets by dividing different events involved into two parts: base and novel. Models are required to conduct procedure planning on the novel set after being trained on the base subset. During the data collection process, we design a multi-stage pipeline to ensure the transferability of procedural knowledge from base events to novel events by evaluating the similarity between the descriptions of different event steps. Based on the collected data, we further propose a simple and general framework specifically designed for OEPP, which formulates the task as a visual-text pair matching problem, and conduct an extensive study with various baseline methods. To examine how well existing multimodal large language models (MLLMs) generalize to the OEPP task, we assess several off-the-shelf MLLMs through both quantitative and qualitative evaluations, thereby establishing valuable benchmarks and providing a detailed and insightful analysis of the results.

## Install

Run from the repository root in a Python 3.12 environment. For GPU training with CUDA 11.8, install a matching PyTorch build first:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.3.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -m pip install huggingface_hub
```

## Get the data

Split I and Split II annotations and action pools are included in `data/`. All precomputed visual features (VideoCLIP and S3D), source videos, and embedding diagnostics are hosted on Hugging Face at [`zhongyangchuwu/OEPP-Dataset`](https://huggingface.co/datasets/zhongyangchuwu/OEPP-Dataset).

Accept the terms on the dataset page, sign in with the same Hugging Face account, and download the archives from the repository root:

```bash
hf auth login
hf download zhongyangchuwu/OEPP-Dataset --repo-type dataset --local-dir oepp-download
(cd oepp-download && sha256sum -c SHA256SUMS.txt)
```

Extract the precomputed features required for baseline training and evaluation (adjusting target paths to match `data/README.md` if customized):

```bash
# VideoCLIP features
tar -xf oepp-download/oepp_features.tar -C data

# S3D features (COIN and CrossTask)
tar -xf oepp-download/oepp_s3d_features.tar -C data
```

Custom feature directories can also be specified via environment variables: `OEPP_VIDEOCLIP_ROOT`, `OEPP_COIN_S3D_ROOT`, and `OEPP_CROSSTASK_S3D_ROOT`. Raw videos are only required for extracting endpoint frames for MLLM evaluation; see the [data guide](data/README.md#download-and-verify) for archive layouts, S3D/VideoCLIP paths, and frame extraction instructions.

## Train and evaluate the baselines

The commands below run on a CUDA GPU with VideoCLIP features on Split I. Use Split II settings (via `--split 2` or the corresponding config) and a separate output directory for Split II experiments.

Train and evaluate the MLP and Transformer baselines:

```bash
python train.py --config MLP_config.yaml --output-dir results/mlp
python train.py --config attention_config.yaml --output-dir results/transformer
python eval.py --config results/mlp/config.yaml
python eval.py --config results/transformer/config.yaml
```

Train PDPP* on a CUDA GPU and evaluate the saved checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python pdpp_train.py --multiprocessing-distributed \
  --evaluate --split 1 --horizon 3 --checkpoint_dir pdpp-t3 \
  --epochs 200 --batch_size 32 --batch_size_val 32 --num_thread_reader 0 \
  --para_ce 1.0 --para_mse 0.2 --seed 42
CUDA_VISIBLE_DEVICES=0 python pdpp_train.py --eval-only \
  --split 1 --horizon 3 --checkpoint_dir pdpp-t3 \
  --batch_size_val 32 --num_thread_reader 0 --seed 42
```

Run any entry point with `--help` for full options. When changing the horizon, use a new output directory and evaluate with the corresponding checkpoint and config.

## Evaluate multimodal language models

Follow the [data guide](data/README.md#prepare-table-v-frames) to extract the six endpoint images for each Table V window from the source videos. Set your provider's API key as an environment variable using [`.env.example`](.env.example) as a reference; the scripts read environment variables directly and do not load a `.env` file. The examples below use OpenRouter; `openai` and `gemini` providers are also supported.

| File | Paper setting |
|---|---|
| [`appendix_e.json`](mllm/prompts/appendix_e.json) | Appendix E GPT prompt and example response (reference only). |
| [`table_v.json`](mllm/prompts/table_v.json) | Table V, six-image Base evaluation, separate action pool. |
| [`table_v_novel.json`](mllm/prompts/table_v_novel.json) | Table V, six-image Novel evaluation, separate action pool. |
| [`paired.json`](mllm/prompts/paired.json) | Section V-C candidate-pool comparison; shared prompt across both pool settings. |
| [`pools.json`](mllm/prompts/pools.json) | Ordered action lists for Table V and the Section V-C separate/161-action comparison. |

```bash
VISION_MODEL='qwen/qwen3.5-397b-a17b'
MANIFEST=data/mllm/manifests/t3.jsonl

# Table V: original prompt with separate Base and Novel action pools
python -m mllm.eval_mllm --manifest "$MANIFEST" --frames-root data/mllm \
  --protocol table-v --pool-mode separate --provider openrouter --model "$VISION_MODEL" \
  --output outputs/table-v-t3.jsonl
python -m mllm.score --manifest "$MANIFEST" --protocol table-v --pool-mode separate \
  --predictions outputs/table-v-t3.jsonl

# Paired candidate-pool comparison (separate vs. 161-action union)
# Omit --openrouter-route if the provider route is unavailable.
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

Repeat with `data/mllm/manifests/t4.jsonl` and distinct output filenames for $T=4$. The paired protocol keeps the example-free prompt and six endpoint images fixed across both arms, changing only the candidate pool (`separate`: 122 Base and 55 Novel actions; `union`: all 161 actions for both partitions). The scoring script reports Success Rate (SR), positional accuracy (Acc), and mean set intersection-over-union (mIoU). Pass `--strict-pool` to score windows containing any out-of-pool action as zero.

## Reproduce the embedding diagnostics (Appendix G)

Extract `oepp_embedding_diagnostics.tar` into `data/` or provide raw embeddings or per-step CSV tables following the [data guide](data/README.md):

```bash
tar -xf oepp-download/oepp_embedding_diagnostics.tar -C data
python analysis/embedding_diag.py --input-root data/embedding_diagnostics \
  --output-dir outputs/embedding_diagnostics --horizons 3
```

The script reports cosine similarity and mean squared error against aligned ground-truth action embeddings, candidate margin over the strongest distractor, and per-step top-1 accuracy grouped by horizon, model (Transformer, MLP, PDPP*), and partition. Include `4` in `--horizons` when $T=4$ per-step inputs are provided.

To plot the paper's reference cosine similarity and MSE figure for both horizons without embedding files:

```bash
python analysis/embedding_diag.py --reference-only --output-dir outputs/embedding_reference
```

## Acknowledgments and license

We thank the [COIN](https://coin-dataset.github.io/) and [CrossTask](https://github.com/DmZhukov/CrossTask) authors for releasing their datasets, and the [P3IV](https://github.com/JoeHEZHAO/procedure-planing) and [PDPP](https://github.com/MCG-NJU/PDPP) authors for their baseline implementations. The code is released under the [MIT License](LICENSE). Dataset assets are for academic research only and remain subject to the original rights holders' terms.

## Citation

```bibtex
@unpublished{wu-oepp,
  title   = {Open-Event Procedure Planning in Instructional Videos},
  author  = {Wu, Yilu and Wang, Hanlin and Han, Jiarui and Wang, Jing and Zhu, Chenhui and Wang, Limin},
  note    = {Manuscript}
}
```
