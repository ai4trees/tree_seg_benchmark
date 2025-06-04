#!/bin/bash

# each dataset to prepare is treatet as a separate SLURM array task

#SBATCH --array=0-5 # number of array tasks must be equal to the number of datasets to prepare
#SBATCH --account sci-doellner
#SBATCH --job-name dataset_preparation
#SBATCH --output=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/dataset_preparation/dataset_preparation_%a.out
#SBATCH --error=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/dataset_preparation/dataset_preparation_%a.err
#SBATCH --partition gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1  # allocate 1 core / threads for each task
#SBATCH --constraint="ARCH:X86"  # ensure that the jobs run on X86 machines
#SBATCH --ntasks-per-core=1  # ensure that cores are not shared between tasks
#SBATCH --mem=128GB  # allocate 128 GB memory for each task
#SBATCH --gpus=1  # allocate one Nvidia A100 with 40 GB VRAM for each task
#SBATCH --constraint="GPU_SKU:A100&GPU_MEM:40GB"
#SBATCH --time=0-8:00:00  # Set time limit for each task to 8 h

BASE_DIR="/sc/projects/sci-doellner/chair/josafat-mattias.burm"
DATA_DIR="${BASE_DIR}/data/tree_seg_benchmark"
DATA_DIR_CONTAINER="/workspace/data"
DATASET_DIR="1_datasets"
OUTPUT_FOLDER="${DATA_DIR_CONTAINER}/${DATASET_DIR}"

DATASETS=("ForInstance" "ForestSemantic" "LAUTx" "NIBIO_MLS" "TreeLearn" "WythamWoods")
DATASET=${DATASETS[$SLURM_ARRAY_TASK_ID]}

COMMAND="/workspace/venv_utils/bin/python tree_seg_benchmark/scripts/1_prepare_datasets.py ${OUTPUT_FOLDER} --datasets ${DATASET} ---voxel-sizes 0.1,0.05,0.01"

echo "XDG_DATA_HOME=${XDG_DATA_HOME}"
echo "XDG_CACHE_HOME=${XDG_CACHE_HOME}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "DATA_DIR_CONTAINER=${DATA_DIR_CONTAINER}"
echo "COMMAND=${COMMAND}"

srun \
        --container-image=/sc/home/josafat-mattias.burm/images/tree_x_pointtree_gpu.sqsh \
        --container-writable \
        --container-mounts=$DATA_DIR:$DATA_DIR_CONTAINER \
        --container-workdir=/workspace bash -c "${COMMAND}"

echo "Done."