#!/bin/bash

# each dataset to prepare is treatet as a separate SLURM array task

#SBATCH --array=0-23 # number of array tasks must be equal to the number of datasets to prepare
#SBATCH --account sci-doellner
#SBATCH --job-name dataset_preparation
#SBATCH --output=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/metric_computation/gpu/segment_any_tree/metrics_segment_any_tree_%a.out
#SBATCH --error=/sc/home/josafat-mattias.burm/code/tree_seg_benchmark/logs/metric_computation/gpu/segment_any_tree/metrics_segment_any_tree_%a.err
#SBATCH --partition cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4  # allocate 4 cores / threads for each task
#SBATCH --constraint="ARCH:X86"  # ensure that the jobs run on X86 machines
#SBATCH --ntasks-per-core=1  # ensure that cores are not shared between tasks
#SBATCH --mem=64GB  # allocate 64 GB memory for each task
#SBATCH --time=0-8:00:00  # Set time limit for each task to 8 h

BASE_DIR="/sc/projects/sci-doellner/chair/josafat-mattias.burm"
DATA_DIR="${BASE_DIR}/data/tree_seg_benchmark"
DATA_DIR_CONTAINER="/workspace/data"
DATASET_DIR="1_datasets"
DATASET_FOLDER="${DATA_DIR_CONTAINER}/${DATASET_DIR}"
INSTANCE_SEGMENTATION_DIR="2_instance_segmentation/gpu"
INSTANCE_SEGMENTATION_FOLDER="${DATA_DIR_CONTAINER}/${INSTANCE_SEGMENTATION_DIR}"
METRICS_DIR="3_metrics_per_file/gpu"
METRICS_FOLDER="${DATA_DIR_CONTAINER}/${METRICS_DIR}"

DATASETS=("ForInstance" "ForestSemantic" "LAUTx" "NIBIO_MLS" "TreeLearn" "WythamWoods")
DATASET_INDEX=$((SLURM_ARRAY_TASK_ID / 4))
DATASET=${DATASETS[$DATASET_INDEX]}

DETECTION_METRICS_MATCHING_METHODS="panoptic_segmentation,tree_learn,point2tree,for_instance"
SEGMENTATION_METRICS_MATCHING_METHODS="for_ai_net_coverage,panoptic_segmentation,tree_learn,point2tree,for_instance"

ALGORITHM="segment_any_tree"

VOXEL_SIZES=("-1" "0.01" "0.05" "0.1")
VOXEL_SIZE_INDEX=$((SLURM_ARRAY_TASK_ID % 4))
VOXEL_SIZE=${VOXEL_SIZES[$VOXEL_SIZE_INDEX]}

COMMAND="python tree_seg_benchmark/scripts/3_compute_metrics.py compute_metrics_per_file ${DATASET_FOLDER} \
${INSTANCE_SEGMENTATION_FOLDER} ${METRICS_FOLDER} --datasets ${DATASET} --algorithms ${ALGORITHM} \
--detection_metrics_matching_methods ${DETECTION_METRICS_MATCHING_METHODS} \
--segmentation_metrics_matching_methods ${SEGMENTATION_METRICS_MATCHING_METHODS} \
--voxel-sizes ${VOXEL_SIZE}"

echo "XDG_DATA_HOME=${XDG_DATA_HOME}"
echo "XDG_CACHE_HOME=${XDG_CACHE_HOME}"
echo "SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}"
echo "DATA_DIR_CONTAINER=${DATA_DIR_CONTAINER}"
echo "DATASET=${DATASET}"
echo "VOXEL_SIZE=${VOXEL_SIZE}"
echo "COMMAND=${COMMAND}"

srun \
        --container-image=/sc/home/josafat-mattias.burm/images/tree_seg_benchmark_cpu.sqsh \
        --container-writable \
        --container-mounts=$DATA_DIR:$DATA_DIR_CONTAINER \
        --container-workdir=/workspace bash -c "${COMMAND}"

echo "Done."