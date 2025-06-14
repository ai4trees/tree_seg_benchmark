#!/bin/bash

# this script should be executed after dataset_preparation_1 and is only used to export the names of the test files
# to input_files.txt

#SBATCH --account sci-doellner
#SBATCH --job-name dataset_preparation
#SBATCH --output=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/dataset_preparation/dataset_preparation_2.out
#SBATCH --error=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/dataset_preparation/dataset_preparation_2.err
#SBATCH --partition gpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --constraint="ARCH:X86"  # ensure that the jobs run on X86 machines
#SBATCH --ntasks-per-core=1
#SBATCH --mem=32GB
#SBATCH --gpus=1
#SBATCH --time=0-0:30:00  # Set time limit to 30 min

BASE_DIR="/sc/projects/sci-doellner/chair/josafat-mattias.burm"
DATA_DIR="${BASE_DIR}/data/tree_seg_benchmark"
DATA_DIR_CONTAINER="/workspace/data"
DATASET_DIR="1_datasets"
OUTPUT_FOLDER="${DATA_DIR_CONTAINER}/${DATASET_DIR}"

COMMAND="python tree_seg_benchmark/scripts/1_prepare_datasets.py ${OUTPUT_FOLDER} --subset test"

echo "XDG_DATA_HOME=${XDG_DATA_HOME}"
echo "XDG_CACHE_HOME=${XDG_CACHE_HOME}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "DATA_DIR_CONTAINER=${DATA_DIR_CONTAINER}"
echo "COMMAND=${COMMAND}"

srun \
        --container-image=/sc/home/josafat-mattias.burm/images/tree_seg_benchmark_cpu.sqsh \
        --container-writable \
        --container-mounts=$DATA_DIR:$DATA_DIR_CONTAINER \
        --container-workdir=/workspace bash -c "${COMMAND}"

echo "Done."