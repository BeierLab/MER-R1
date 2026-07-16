# MER-R1: Multimodal Emotion Reasoning via Slow-Fast Thinking Synergy

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2606.27652-b31b1b.svg)](https://arxiv.org/abs/2606.27652)
[![Model](https://img.shields.io/badge/🤗%20HuggingFace-Model-yellow)](https://huggingface.co/AaronHan/MER-R1)

</div>

---

Official implementation of **MER-R1** for open-vocabulary multimodal emotion reasoning with Qwen2.5-Omni. MER-R1 combines **dual-objective disentanglement** with **slow-fast confidence calibration** to preserve fast thinking's recall-oriented coverage and slow thinking's precision-oriented selectivity.

## Installation

Python 3.10 and a CUDA environment compatible with the PyTorch version in `requirements.txt` are recommended. Create the local Conda environment from the repository root:

```bash
bash affect_r1/create_env.sh
conda activate "$PWD/.conda-env"
```

If `qwen-omni-utils` is installed from a source checkout, export `QWEN_OMNI_UTILS_SRC=/path/to/qwen-omni-utils/src`. Training uses FlashAttention, so install a build compatible with the active CUDA and PyTorch versions.

## Data

The released training metadata is stored in `affect_r1/data/`:

- `sft_5000.jsonl`: SFT records.
- `rl_with_extracted_clues_fixed.jsonl`: RL records used for dual-objective disentanglement and slow-fast confidence calibration.

The emotion-wheel reverse mapping preprocessed to tokenizer IDs is stored at `affect_r1/logit_reward/emotion_token_map_cache.json`. It supports category-level confidence computation and is loaded automatically by the RL trainer. The cache is tokenizer-dependent and should be rebuilt from `affect_r1/emotion_wheel/` when changing the tokenizer.

The JSONL files reference the original media paths; video and audio files are not included. Rewrite the media root before training:

```bash
python3 tools/rebase_data_paths.py \
  affect_r1/data/rl_with_extracted_clues_fixed.jsonl \
  affect_r1/data/rl_with_extracted_clues_local.jsonl \
  --old-root /old/media/root \
  --new-root /new/media/root
```

Use the same command for `sft_5000.jsonl`.

## Supervised Fine-Tuning

The SFT entry point is `affect_r1/submit_sft_fixed.sh`:

```bash
MODEL_PATH=Qwen/Qwen2.5-Omni-7B \
OUTPUT_DIR="$PWD/outputs/mer_r1_sft" \
bash affect_r1/submit_sft_fixed.sh
```

## Reinforcement Learning

The MER-R1 reinforcement-learning entry point is `affect_r1/submit_grpo_gdpo.sh`:

```bash
SFT_MODEL_PATH="$PWD/outputs/mer_r1_sft" \
OUTPUT_DIR="$PWD/outputs/mer_r1_rl" \
bash affect_r1/submit_grpo_gdpo.sh
```

The launcher selects the released RL JSONL and emotion-token cache by default. When using a rebased JSONL, pass an absolute `TRAIN_DATA` path. Set `DRY_RUN=1` to print the training command without launching it.

The main method parameters added by the launcher map to the implementation as follows:

- **Dual-objective disentanglement:** `--reward_funcs` and `--reward_weights` define the separate recall and precision objectives. The current compatibility flags `--use_gdpo` and `--gdpo_batch_norm` enable their per-objective advantage normalization and optional batch normalization. The objectives are implemented in `affect_r1/affect_reward.py`, and their advantages are combined in `src/open-r1-multimodal/src/open_r1/trainer/grpo_trainer.py`.
- **Slow-fast confidence calibration:** `LOGIT_MICRO_RECALL_WEIGHT`, `LOGIT_MICRO_PRECISION_WEIGHT`, and `LOGIT_MICRO_SCORE_MODE` are passed to the corresponding `--logit_micro_*` arguments. Category-level confidence and slow-fast gaps are computed in `affect_r1/logit_reward/` and integrated into training in `src/open-r1-multimodal/src/open_r1/trainer/grpo_trainer.py`.

Multi-node and cluster settings can be supplied through the environment variables documented in the launch script.

## Inference

Run MER-UniBench inference with the trained checkpoint:

```bash
MODEL_PATH="$PWD/outputs/mer_r1_rl/checkpoint-final" \
DATASET_ROOT=/path/to/MER-UniBench \
OUTPUT_ROOT="$PWD/outputs/mer_unibench" \
RUN_NAME=mer-r1 \
CKPT_NAME=checkpoint-final \
bash affect_r1/merbench/submit_merbench_infer.sh
```

Select datasets with a comma-separated `DATASETS` value. The script supports local execution by default and cluster submission with `RUN_MODE=cluster`.

## Evaluation

Evaluate the generated JSONL predictions:

```bash
DATASET_ROOT=/path/to/MER-UniBench \
OUTPUT_ROOT="$PWD/outputs/mer_unibench" \
RUN_NAME=mer-r1 \
CKPT_NAME=checkpoint-final \
DATASETS=OVMERDPlus,MER2024,MELD \
bash affect_r1/merbench/run_merbench_eval.sh
```

The default `ANSWER_SELECTION=full` evaluates the complete answer. Set `SKIP_LLM=1` when LLM-based sentiment conversion is not needed.

## License

Released under the [Apache License 2.0](LICENSE). Dataset media and pretrained models remain subject to their own licenses.
