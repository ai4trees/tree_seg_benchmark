#!/bin/bash

# each file to process is treatet as a separate SLURM array task

#SBATCH --array=0-36 # number of array tasks must be equal to the number of files to process
#SBATCH --account sci-doellner
#SBATCH --job-name tree_x_pointtree_original_gpu
#SBATCH --output=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/tree_x_pointtree_original_gpu/tree_x_pointtree_original_gpu_%a.out
#SBATCH --error=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/tree_x_pointtree_original_gpu/tree_x_pointtree_original_gpu_%a.err
#SBATCH --partition gpu
#SBATCH --ntasks=1  # Create one task per file to process
#SBATCH --cpus-per-task=32  # allocate 32 cores / threads for each task
#SBATCH --constraint="ARCH:X86"  # ensure that the jobs run on X86 machines
#SBATCH --ntasks-per-core=1  # ensure that cores are not shared between tasks
#SBATCH --mem=256GB  # allocate 256 GB memory for each task
#SBATCH --gpus=a100:1  # allocate one Nvidia A100 with 40 GB VRAM for each task
#SBATCH --constraint="GPU_SKU:A100&GPU_MEM:40GB,GPU_GEN:AMPERE,CPU_FRQ:2.25GHz,CPU_MNF:AMD,CPU_PROD:EPYC,CPU_GEN:ROME,CPU_SKU:7742"
#SBATCH --time=0-20:00:00  # Set time limit for each task to 20 h

BASE_DIR="/sc/projects/sci-doellner/chair/josafat-mattias.burm"
DATA_DIR="${BASE_DIR}/data/tree_seg_benchmark"
DATA_DIR_CONTAINER="/workspace/data"
DATASET_DIR="1_datasets"
INSTANCE_SEGMENTATION_DIR="2_instance_segmentation/gpu/tree_x_pointtree_original"

mapfile -t INPUT_FILES < "${DATA_DIR}/${DATASET_DIR}/input_files.txt"
INPUT_FILE=${INPUT_FILES[$SLURM_ARRAY_TASK_ID]}

SUBFOLDER_PATH=$(echo $INPUT_FILE | sed -E 's|/data/|/|g' | sed -E 's|(.*)/[^/]+.laz|\1|')
FILE_NAME=$(echo $INPUT_FILE | sed -E 's|.*/([^/]+).laz|\1|')
INPUT_FILE="${DATA_DIR_CONTAINER}/${DATASET_DIR}/${INPUT_FILE}"

OUTPUT_FOLDER="${DATA_DIR_CONTAINER}/${INSTANCE_SEGMENTATION_DIR}/${SUBFOLDER_PATH}"
METRICS_FILE="${OUTPUT_FOLDER}/${FILE_NAME}_metrics.csv"
COMMAND="/workspace/venv_utils/bin/python tree_x_pointtree.py ${INPUT_FILE} ${OUTPUT_FOLDER} --preset "Original" --performance-metrics-file ${METRICS_FILE}"

echo "XDG_DATA_HOME=${XDG_DATA_HOME}"
echo "XDG_CACHE_HOME=${XDG_CACHE_HOME}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "DATA_DIR_CONTAINER=${DATA_DIR_CONTAINER}"
echo "INPUT_FILE=${INPUT_FILE}"
echo "OUTPUT_FOLDER=${OUTPUT_FOLDER}"
echo "METRICS_FILE=${METRICS_FILE}"
echo "COMMAND=${COMMAND}"

srun \
        --container-image=/sc/home/josafat-mattias.burm/images/tree_x_pointtree_gpu.sqsh \
        --container-writable \
        --container-mounts=$DATA_DIR:$DATA_DIR_CONTAINER \
        --container-workdir=/workspace bash -c "${COMMAND}"

echo "Done."