#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="block_merging"
INPUT_LIST_FILE="/workspace/data-2/pointtorch-neurips/evaluation/input_files_for_instance_v2_val.txt"
DATASET_FOLDER="/workspace/data/Data/tree_seg_benchmark/1_datasets"
OUTPUT_FOLDER="/workspace/data-2/pointtorch-neurips/evaluation/2_instance_segmentation/${RUN_NAME}"
# CHECKPOINT_PATH="/workspace/data-2/pointtorch-neurips/checkpoints/tree_mix_v8-2899_patched.ckpt"
CHECKPOINT_PATH="/workspace/data-2/pointtorch-neurips/checkpoints/baseline/baseline_v9-2899-0.70_patched.ckpt"

mkdir -p "${OUTPUT_FOLDER}"

while IFS= read -r INPUT_FILE || [[ -n "${INPUT_FILE}" ]]; do
    INPUT_FILE="${INPUT_FILE//$'\r'/}"

    [[ -z "${INPUT_FILE}" ]] && continue
    [[ "${INPUT_FILE}" =~ ^[[:space:]]*# ]] && continue

    INPUT_DIR="$(dirname "${INPUT_FILE}")"
    OUTPUT_INPUT_DIR="${INPUT_DIR//\/data\//\/}"
    FILE_NAME="$(basename "${INPUT_FILE}")"
    FILE_NAME="${FILE_NAME%.*}"

    if [[ "${OUTPUT_INPUT_DIR}" == "." ]]; then
        RUN_OUTPUT_FOLDER="${OUTPUT_FOLDER}"
    else
        RUN_OUTPUT_FOLDER="${OUTPUT_FOLDER}/${OUTPUT_INPUT_DIR}"
    fi
    METRICS_FILE="${RUN_OUTPUT_FOLDER}/${FILE_NAME}_metrics.csv"

    mkdir -p "${RUN_OUTPUT_FOLDER}"

    echo ${INPUT_FILE}
    echo ${FILE_NAME}
    echo "${DATASET_FOLDER}/${INPUT_FILE}"
    echo "${RUN_OUTPUT_FOLDER}"

    /workspace/venv_utils/bin/python \
        /workspace/code/tree_seg_benchmark/setup/pointtorch/run_pointtorch.py \
        "${DATASET_FOLDER}/${INPUT_FILE}" \
        "${RUN_OUTPUT_FOLDER}" \
        --source_dir /workspace/code/pointtorch-6 \
        --config /workspace/code/pointtorch-6/configs/evaluation/${RUN_NAME}.yaml \
        --checkpoint_path "${CHECKPOINT_PATH}" \
        --performance-metrics-file "${METRICS_FILE}"
done < "${INPUT_LIST_FILE}"
