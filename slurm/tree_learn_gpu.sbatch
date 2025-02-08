#!/bin/bash

# each file to process as treatet as a separate SLURM task

#SBATCH --account doellner
#SBATCH --job-name tree_learn
#SBATCH --output tree_learn.out
#SBATCH --partition sorcery  # GPU partition
#SBATCH --ntasks=3  # Number of tasks must be set to the number of files
#SBATCH --cpus-per-task=32  # allocate 32 cores / threads for each task
#SBATCH --ntasks-per-core=1  # ensure that cores are not shared between tasks
#SBATCH --mem-per-cpu=32GB  # allocate 32 GB memory for each task
#SBATCH --gpus-per-task=1  # allocate one Nvidia A100 with 40 GB VRAM for each task
#SBATCH --constraint="GPU_SKU:A100&GPU_MEM:40GB"
#SBATCH --time=0-05:00:00  # Set time limit for each task to 5 h

# three job steps that run one task each
(srun --ntasks=1 --cpus-per-task=1 sleep 5s && echo "1") &
(srun --ntasks=1 --cpus-per-task=1 sleep 10s && echo "2") &
(srun --ntasks=1 --cpus-per-task=1 sleep 15s && echo "3") &
wait

DATA_DIR="/hpi/fs00/share/fg-doellner/josafat-mattias.burm/tree_seg_benchmark"
DATA_DIR_CONTAINER="/workspace/data"
DATASET_DIR="1_datasets"
INSTANCE_SEGMENTATION_DIR="2_instance_segmentation/gpu"

mapfile -t INPUT_FILES < "${DATA_DIR}/${DATASET_DIR}/input_files.txt"
INPUT_FILE=${INPUT_FILES[$SLURM_ARRAY_TASK_ID]}

SUBFOLDER_PATH=$(echo $INPUT_FILE sed -E 's|(.*)/data/(.*)/[^/]+.laz|\1/\2|')
FILE_NAME=$(echo $INPUT_FILE sed -E 's|(.*)/[^/]+.laz|\2|')
INPUT_FILE="${DATA_DIR_CONTAINER}/${DATASET_DIR}/${INPUT_FILE}"

OUTPUT_FOLDER="${DATA_DIR_CONTAINER}/${INSTANCE_SEGMENTATION_DIR}/gpu/${SUBFOLDER_PATH}"
METRICS_FILE="${OUTPUT_FOLDER}/${FILE_NAME}_metrics.csv"

echo $INPUT_FILE
echo $OUTPUT_FOLDER
echo $METRICS_FILE

(srun   --container-image=josafatburmeister/treelearn \
        --container-writable \
        --container-mounts=$DATA_ROOT_DIR:/workspace/data \
        --container-workdir \
        /workspace/data python tree_learn.py $INPUT_FILE $OUTPUT_FOLDER --performance-metrics-file $METRICS_FILE) &
wait