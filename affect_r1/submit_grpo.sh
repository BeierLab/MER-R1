#!/usr/bin/env bash
set -euo pipefail

# MER-R1: GRPO with dual-objective disentanglement and slow-fast confidence calibration.
# RUN_MODE=local executes torchrun directly; RUN_MODE=cluster submits through sco.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OPEN_R1_ROOT="${PROJECT_ROOT}/src/open-r1-multimodal"

: "${SFT_MODEL_PATH:?Set SFT_MODEL_PATH to a local checkpoint or model identifier.}"
TRAIN_DATA="${TRAIN_DATA:-${SCRIPT_DIR}/data/rl_with_extracted_clues_fixed.jsonl}"

RUN_MODE="${RUN_MODE:-local}"
DRY_RUN="${DRY_RUN:-0}"
RUN_NAME="${RUN_NAME:-mer_r1_grpo}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"
DATA_CONFIG="${DATA_CONFIG:-${SCRIPT_DIR}/data/rl_config.yaml}"
DEEPSPEED_CONFIG="${DEEPSPEED_CONFIG:-${OPEN_R1_ROOT}/run_scripts/zero3_offload.json}"

NUM_NODES="${NUM_NODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-16666}"
NODE_RANK="${NODE_RANK:-${RANK:-0}}"

LOGIT_MICRO_RECALL_WEIGHT="${LOGIT_MICRO_RECALL_WEIGHT:-0.1}"
LOGIT_MICRO_PRECISION_WEIGHT="${LOGIT_MICRO_PRECISION_WEIGHT:-0.1}"
LOGIT_MICRO_SCORE_MODE="${LOGIT_MICRO_SCORE_MODE:-word}"
DUAL_OBJECTIVE_BATCH_NORM="${DUAL_OBJECTIVE_BATCH_NORM:-false}"

REPORT_TO="${REPORT_TO:-none}"
export WANDB_PROJECT="${WANDB_PROJECT:-MER-R1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TRAIN_DATA
export NCCL_SOCKET_TIMEOUT="${NCCL_SOCKET_TIMEOUT:-3600}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-eth0}"

PYTHONPATH_PARTS=("${PROJECT_ROOT}" "${SCRIPT_DIR}" "${OPEN_R1_ROOT}/src")
if [[ -n "${QWEN_OMNI_UTILS_SRC:-}" ]]; then
    PYTHONPATH_PARTS+=("${QWEN_OMNI_UTILS_SRC}")
fi
PYTHONPATH_VALUE="$(IFS=:; echo "${PYTHONPATH_PARTS[*]}")"
export PYTHONPATH="${PYTHONPATH_VALUE}${PYTHONPATH:+:${PYTHONPATH}}"

LOG_FILE="${OUTPUT_DIR}/grpo_train_$(date +%Y%m%d_%H%M%S).log"
if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${OUTPUT_DIR}"
fi

TRAIN_ARGS=(
    "${OPEN_R1_ROOT}/src/open_r1/grpo_qwenomni.py"
    --deepspeed "${DEEPSPEED_CONFIG}"
    --output_dir "${OUTPUT_DIR}"
    --model_name_or_path "${SFT_MODEL_PATH}"
    --dataset_name "${DATA_CONFIG}"
    --learning_rate 2e-6
    --beta 0.04
    --epsilon 0.2
    --max_prompt_length 2048
    --max_completion_length 1024
    --num_generations 4
    --per_device_train_batch_size 1
    --gradient_accumulation_steps 2
    --freeze_vision_modules true
    --logging_steps 1
    --bf16
    --torch_dtype bfloat16
    --data_seed 42
    --report_to "${REPORT_TO}"
    --scale_rewards false
    --reward_funcs affect_reward.emotion_precision_reward affect_reward.emotion_recall_reward affect_reward.format_reward
    --reward_weights 1.0 1.0 0.1
    --logit_reward_scale_method tanh
    --logit_micro_recall_weight "${LOGIT_MICRO_RECALL_WEIGHT}"
    --logit_micro_precision_weight "${LOGIT_MICRO_PRECISION_WEIGHT}"
    --logit_micro_score_mode "${LOGIT_MICRO_SCORE_MODE}"
    --use_dual_objective true
    --dual_objective_batch_norm "${DUAL_OBJECTIVE_BATCH_NORM}"
    --use_audio_in_video true
    --gradient_checkpointing true
    --log_completions true
    --attn_implementation flash_attention_2
    --num_train_epochs 1
    --run_name "${RUN_NAME}"
    --save_steps 500
    --save_only_model false
    --max_grad_norm 1.0
    --dataloader_num_workers 16
)

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

run_local() {
    local command=(
        torchrun
        --nproc_per_node "${GPUS_PER_NODE}"
        --nnodes "${NUM_NODES}"
        --node_rank "${NODE_RANK}"
        --master_addr "${MASTER_ADDR}"
        --master_port "${MASTER_PORT}"
        "${TRAIN_ARGS[@]}"
    )
    echo "MER-R1 training command:"
    print_command "${command[@]}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    cd "${OPEN_R1_ROOT}"
    "${command[@]}" 2>&1 | tee -a "${LOG_FILE}"
}

submit_cluster() {
    : "${WORKSPACE:?Set WORKSPACE for cluster submission.}"
    : "${PARTITION:?Set PARTITION for cluster submission.}"
    : "${CONTAINER_IMAGE:?Set CONTAINER_IMAGE for cluster submission.}"
    : "${STORAGE_MOUNT:?Set STORAGE_MOUNT for cluster submission.}"
    : "${WORKER_SPEC:?Set WORKER_SPEC for cluster submission.}"

    local quoted_train_args
    printf -v quoted_train_args ' %q' "${TRAIN_ARGS[@]}"
    local quoted_root quoted_pythonpath quoted_train_data quoted_output quoted_log
    local quoted_wandb_project quoted_wandb_mode quoted_nccl_timeout
    local quoted_nccl_debug quoted_nccl_ib quoted_nccl_iface
    printf -v quoted_root '%q' "${OPEN_R1_ROOT}"
    printf -v quoted_pythonpath '%q' "${PYTHONPATH_VALUE}"
    printf -v quoted_train_data '%q' "${TRAIN_DATA}"
    printf -v quoted_output '%q' "${OUTPUT_DIR}"
    printf -v quoted_log '%q' "${LOG_FILE}"
    printf -v quoted_wandb_project '%q' "${WANDB_PROJECT}"
    printf -v quoted_wandb_mode '%q' "${WANDB_MODE}"
    printf -v quoted_nccl_timeout '%q' "${NCCL_SOCKET_TIMEOUT}"
    printf -v quoted_nccl_debug '%q' "${NCCL_DEBUG}"
    printf -v quoted_nccl_ib '%q' "${NCCL_IB_DISABLE}"
    printf -v quoted_nccl_iface '%q' "${NCCL_SOCKET_IFNAME}"

    local remote_command
    remote_command="set -euo pipefail; ${CLUSTER_ENV_SETUP:-true}; cd ${quoted_root}; mkdir -p ${quoted_output}; export PYTHONPATH=${quoted_pythonpath} TRAIN_DATA=${quoted_train_data} WANDB_PROJECT=${quoted_wandb_project} WANDB_MODE=${quoted_wandb_mode} NCCL_SOCKET_TIMEOUT=${quoted_nccl_timeout} NCCL_DEBUG=${quoted_nccl_debug} NCCL_IB_DISABLE=${quoted_nccl_ib} NCCL_SOCKET_IFNAME=${quoted_nccl_iface}; torchrun --nproc_per_node ${GPUS_PER_NODE} --nnodes ${NUM_NODES} --node_rank \${RANK:-0} --master_addr \${MASTER_ADDR:-127.0.0.1} --master_port \${MASTER_PORT:-16666}${quoted_train_args} >> ${quoted_log} 2>&1"

    echo "MER-R1 cluster command: ${remote_command}"
    [[ "${DRY_RUN}" == "1" ]] && return 0
    sco acp jobs create \
        --workspace-name "${WORKSPACE}" \
        -p "${PARTITION}" \
        --container-image-url "${CONTAINER_IMAGE}" \
        --storage-mount "${STORAGE_MOUNT}" \
        --training-framework pytorch \
        --worker-spec "${WORKER_SPEC}" \
        --worker-nodes "${NUM_NODES}" \
        --job-name "${JOB_NAME:-mer-r1-grpo}" \
        --command "${remote_command}"
}

case "${RUN_MODE}" in
    local) run_local ;;
    cluster) submit_cluster ;;
    *) echo "RUN_MODE must be 'local' or 'cluster'" >&2; exit 2 ;;
esac
