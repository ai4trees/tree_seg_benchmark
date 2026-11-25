#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="no_query_filtering"
INPUT_LIST_FILE="/workspace/data-2/wacv/evaluation_cluster/input_files_tree_learn.txt"
DATASET_FOLDER="/workspace/data/Data/tree_seg_benchmark/1_datasets"
OUTPUT_FOLDER="/workspace/data-2/wacv/evaluation_local/2_instance_segmentation/profiling_query_filtering/${RUN_NAME}"
OUTPUT_FORMAT="ply"
CHECKPOINT_PATH="/workspace/data-2/wacv/supplementary_material/checkpoints/baseline_v1-2999_sm.ckpt"

mkdir -p "${OUTPUT_FOLDER}"

while IFS= read -r INPUT_FILE || [[ -n "${INPUT_FILE}" ]]; do
    INPUT_FILE="${INPUT_FILE//$'\r'/}"

    [[ -z "${INPUT_FILE}" ]] && continue
    [[ "${INPUT_FILE}" =~ ^[[:space:]]*# ]] && continue

    INPUT_DIR="$(dirname "${INPUT_FILE}")"
    OUTPUT_INPUT_DIR="/${INPUT_DIR}/"
    OUTPUT_INPUT_DIR="${OUTPUT_INPUT_DIR//\/data\//\/}"
    OUTPUT_INPUT_DIR="${OUTPUT_INPUT_DIR#/}"
    OUTPUT_INPUT_DIR="${OUTPUT_INPUT_DIR%/}"
    [[ -z "${OUTPUT_INPUT_DIR}" ]] && OUTPUT_INPUT_DIR="."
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
        --source_dir /workspace/code/pointtorch-5 \
        --config /workspace/code/pointtorch-6/configs/evaluation/tree_seg_benchmark/predict.yaml \
        --checkpoint_path "${CHECKPOINT_PATH}" \
        --performance-metrics-file "${METRICS_FILE}" \
        --output_format "${OUTPUT_FORMAT}"
done < "${INPUT_LIST_FILE}"
