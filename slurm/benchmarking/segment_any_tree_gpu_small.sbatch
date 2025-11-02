#!/bin/bash

# each file to process is treated as a separate SLURM array task

#SBATCH --array=0,1,7,8,10,41,44,52,69,71  # IDs of the example point cloud files used for benchmarking computational efficiency 
#SBATCH --account sci-doellner
#SBATCH --job-name segment_any_tree_gpu_small
#SBATCH --output=/sc/home/josafat-mattias.burmeister/code/tree_seg_benchmark/logs/segment_any_tree_gpu_small/segment_any_tree_gpu_small_%a.out
#SBATCH --error=/sc/home/josafat-mattias.burmeister/code/tree_seg_benchmark/logs/segment_any_tree_gpu_small/segment_any_tree_gpu_small_%a.err
#SBATCH --partition gpu
#SBATCH --ntasks=1  # Create one task per file to process
#SBATCH --cpus-per-task=16  # allocate 16 cores / threads for each task
#SBATCH --constraint="ARCH:X86"  # ensure that the jobs run on X86 machines
#SBATCH --ntasks-per-core=1  # ensure that cores are not shared between tasks
#SBATCH --mem=32GB  # allocate 32 GB memory for each task
#SBATCH --gpus=a100:1  # allocate one Nvidia A100 with 40 GB VRAM for each task
#SBATCH --constraint="GPU_SKU:A100&GPU_MEM:40GB,GPU_GEN:AMPERE,CPU_FRQ:2.20GHz,CPU_MNF:AMD,CPU_PROD:EPYC,CPU_GEN:MILAN,CPU_SKU:7413"
#SBATCH --time=0-20:00:00  # Set time limit for each task to 20 h

BASE_DIR="/sc/projects/sci-doellner/chair/josafat-mattias.burm"
DATA_DIR="${BASE_DIR}/data/tree_seg_benchmark"
DATA_DIR_CONTAINER="/workspace/data"
DATASET_DIR="1_datasets"
INSTANCE_SEGMENTATION_DIR="2_instance_segmentation/gpu_small/segment_any_tree"

mapfile -t INPUT_FILES < "${DATA_DIR}/${DATASET_DIR}/input_files.txt"
INPUT_FILE=${INPUT_FILES[$SLURM_ARRAY_TASK_ID]}

SUBFOLDER_PATH=$(echo $INPUT_FILE | sed -E 's|/data/|/|g' | sed -E 's|(.*)/[^/]+.laz|\1|')
FILE_NAME=$(echo $INPUT_FILE | sed -E 's|.*/([^/]+).laz|\1|')
INPUT_FILE="${DATA_DIR_CONTAINER}/${DATASET_DIR}/${INPUT_FILE}"

OUTPUT_FOLDER="${DATA_DIR_CONTAINER}/${INSTANCE_SEGMENTATION_DIR}/${SUBFOLDER_PATH}"
METRICS_FILE="${OUTPUT_FOLDER}/${FILE_NAME}_metrics.csv"
COMMAND="/workspace/venv_utils/bin/python segment_any_tree.py ${INPUT_FILE} ${OUTPUT_FOLDER} --performance-metrics-file ${METRICS_FILE} --source-dir /workspace/SegmentAnyTree"

echo "XDG_DATA_HOME=${XDG_DATA_HOME}"
echo "XDG_CACHE_HOME=${XDG_CACHE_HOME}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "DATA_DIR_CONTAINER=${DATA_DIR_CONTAINER}"
echo "INPUT_FILE=${INPUT_FILE}"
echo "OUTPUT_FOLDER=${OUTPUT_FOLDER}"
echo "METRICS_FILE=${METRICS_FILE}"
echo "COMMAND=${COMMAND}"

srun \
        --container-image=/sc/home/josafat-mattias.burmeister/images/segment_any_tree_gpu.sqsh \
        --container-writable \
        --container-mounts=$DATA_DIR:$DATA_DIR_CONTAINER \
        --container-workdir=/workspace bash -c "${COMMAND}"

echo "Done."