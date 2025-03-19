"""Script for computing the evaluation metrics for each dataset and algorithm."""

from pathlib import Path
from typing import List, Literal, Optional, Union, cast

import fire
import numpy as np
import pandas as pd
from pointtorch import read
from pointtorch.operations.numpy import make_labels_consecutive
from pointtree.evaluation import evaluate_instance_segmentation

from tree_seg_benchmark.datasets import (
    ForInstanceDataset,
    ForestSemanticDataset,
    LautXDataset,
    NibioMlsDataset,
    TreeLearnDataset,
    WythamWoodsDataset,
)


def compute_total_metrics(
    group_by: str,
    metrics_per_file: Optional[pd.DataFrame] = None,
    metrics_per_file_per_instance: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Computes the total per-group metrics, aggregating the results of all files.
    """

    if metrics_per_file is None and metrics_per_file_per_instance is None:
        raise ValueError("Either metrics_per_file and metrics_per_file_per_instance must not be None.")

    total_metrics = {}
    if metrics_per_file is not None:
        assert len(metrics_per_file["Algorithm"].unique()) == 1
        assert len(metrics_per_file[group_by].unique()) == 1

        total_metrics["Algorithm"] = metrics_per_file["Algorithm"].unique()[0]
        total_metrics[group_by] = metrics_per_file[group_by].unique()[0]
    else:
        metrics_per_file_per_instance = cast(pd.DataFrame, metrics_per_file_per_instance)
        assert len(metrics_per_file_per_instance["Algorithm"].unique()) == 1
        assert len(metrics_per_file_per_instance[group_by].unique()) == 1

        total_metrics["Algorithm"] = metrics_per_file_per_instance["Algorithm"].unique()[0]
        total_metrics[group_by] = metrics_per_file_per_instance[group_by].unique()[0]

    total_metrics["File"] = "Total"

    if (
        metrics_per_file is not None
        and "DetectionTP" in metrics_per_file.columns
        and "DetectionFP" in metrics_per_file.columns
        and "DetectionFN" in metrics_per_file.columns
    ):
        total_metrics["DetectionTP"] = metrics_per_file["DetectionTP"].to_numpy().sum()
        total_metrics["DetectionFP"] = metrics_per_file["DetectionFP"].to_numpy().sum()
        total_metrics["DetectionFN"] = metrics_per_file["DetectionFN"].to_numpy().sum()
        total_metrics["DetectionPrecision"] = total_metrics["DetectionTP"] / (
            total_metrics["DetectionTP"] + total_metrics["DetectionFP"]
        )
        total_metrics["DetectionRecall"] = total_metrics["DetectionTP"] / (
            total_metrics["DetectionTP"] + total_metrics["DetectionFN"]
        )
        total_metrics["DetectionCommissionError"] = total_metrics["DetectionFP"] / (
            total_metrics["DetectionTP"] + total_metrics["DetectionFP"]
        )
        total_metrics["DetectionOmissionError"] = total_metrics["DetectionFN"] / (
            total_metrics["DetectionTP"] + total_metrics["DetectionFN"]
        )
        total_metrics["DetectionF1Score"] = (
            2
            * total_metrics["DetectionTP"]
            / (2 * total_metrics["DetectionTP"] + total_metrics["DetectionFN"] + total_metrics["DetectionFP"])
        )

    if metrics_per_file_per_instance is not None:
        if "IoU" in metrics_per_file_per_instance.columns:
            total_metrics["SegmentationMeanIoU"] = metrics_per_file_per_instance["IoU"].to_numpy().mean()
        if "Precision" in metrics_per_file_per_instance.columns:
            total_metrics["SegmentationMeanPrecision"] = metrics_per_file_per_instance["Precision"].to_numpy().mean()
        if "Recall" in metrics_per_file_per_instance.columns:
            total_metrics["SegmentationMeanRecall"] = metrics_per_file_per_instance["Recall"].to_numpy().mean()

    return pd.DataFrame([total_metrics])


def compute_metrics(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    instance_segmentation_folder: str,
    dataset_folder: str,
    output_folder: str,
    voxel_sizes: Optional[Union[float, List[float]]] = None,
    group_by: Literal[
        "All",
        "Dataset",
        "Platform",
        "Season",
        "StandType",
        "DevelopmentStage",
        "Stratification",
        "CrownClosure",
        "Understorey",
    ] = "Dataset",
    subset: Literal["train", "val", "dev", "test"] = "test",
    detection_metrics_matching_method: Union[str, List[str]] = "panoptic_segmentation",
    segmentation_metrics_matching_method: Union[str, List[str]] = "for_ai_net_coverage",
) -> None:
    """Computes the evaluation metrics for each dataset and algorithm."""

    algorithms = [
        ("raycloudtools", "RayCloudTools"),
        ("tree_learn", "TreeLearn"),
        ("segment_any_tree", "SegmentAnyTree"),
        ("point2tree", "Point2tree"),
        ("for_ai_net", "ForAINet"),
        ("tree_x_r", "treeX (R)"),
        ("treeseg", "treeseg"),
    ]
    for_instance_subset: Literal["dev", "test", None] = None
    if subset == "test":
        for_instance_subset = "test"
    elif subset is not None:
        for_instance_subset = "dev"

    nibio_mls_subset: Literal["train", "val", "test", None] = None
    if subset in ["train", "val", "test"]:
        nibio_mls_subset = subset  # type: ignore[assignment]
    elif subset is not None:
        nibio_mls_subset = "val"

    datasets = [
        ForInstanceDataset(dataset_folder, subset=for_instance_subset),
        ForestSemanticDataset(dataset_folder),
        LautXDataset(dataset_folder),
        NibioMlsDataset(dataset_folder, subset=nibio_mls_subset),
        TreeLearnDataset(dataset_folder),
        WythamWoodsDataset(dataset_folder),
    ]

    evaluation_voxel_sizes: List[Optional[float]] = [None]
    if voxel_sizes is not None:
        if isinstance(voxel_sizes, float):
            evaluation_voxel_sizes.append(voxel_sizes)
        else:
            evaluation_voxel_sizes.extend(voxel_sizes)

    groupings: List[
        Literal[
            "Dataset",
            "Platform",
            "Season",
            "StandType",
            "DevelopmentStage",
            "Stratification",
            "CrownClosure",
            "Understorey",
        ]
    ]
    if group_by == "All":
        groupings = [
            "Dataset",
            "Platform",
            "Season",
            "StandType",
            "DevelopmentStage",
            "Stratification",
            "CrownClosure",
            "Understorey",
        ]
    else:
        groupings = [group_by]

    for group_by in groupings:  # pylint: disable=redefined-argument-from-local,too-many-nested-blocks
        groups = []

        if group_by == "Dataset":
            groups = ["ForInstance", "ForestSemantic", "LAUTx", "NIBIO_MLS", "TreeLearn", "WythamWoods"]
        elif group_by == "Platform":
            groups = ["tls", "pls", "uls"]
        elif group_by == "Season":
            groups = ["leaf-on", "leaf-off"]
        elif group_by == "StandType":
            groups = ["coniferous", "deciduous", "mixed", "coniferous-dominated", "decidous-dominated"]
        elif group_by == "DevelopmentStage":
            groups = ["pole stand", "timber stand", "mature stand"]
        elif group_by == "Stratification":
            groups = ["single-layered", "multi-layered", "selection-forest-like"]
        elif group_by == "CrownClosure":
            groups = ["light", "dense"]
        elif group_by == "Understorey":
            groups = ["", "sparse", "moderate", "dense"]
        else:
            raise ValueError(f"Invalid grouping: {group_by}.")

        print("Compute metrics...")
        for voxel_size in evaluation_voxel_sizes:
            print("Voxel size:", voxel_size)
            metrics = []
            metrics_per_xy_partition = []
            metrics_per_z_partition = []
            for algorithm, algorithm_name in algorithms:
                for group in groups:
                    print(group)
                    print(algorithm)
                    metrics_per_file = []
                    metrics_per_file_per_instance = []
                    metrics_per_file_per_instance_per_xy_partition = []
                    metrics_per_file_per_instance_per_z_partition = []

                    for dataset in datasets:
                        dataset_name = dataset.__class__.name
                        for file_id, _ in dataset.files():
                            file_metadata = None
                            for metadata in dataset.metadata():
                                if metadata["File"] == file_id:
                                    file_metadata = metadata
                                    break
                            assert file_metadata is not None

                            if subset != file_metadata["Subset"]:
                                continue

                            if group_by == "Dataset" and dataset_name != group:
                                continue
                            if group_by != "Dataset" and file_metadata[group_by] == group:
                                continue

                            print(file_id)

                            file_path = (
                                Path(instance_segmentation_folder) / algorithm / dataset.__class__.name / file_id
                            ).with_suffix(".laz")
                            if not file_path.exists():
                                continue
                            point_cloud = read(file_path)

                            if voxel_size is not None:
                                downsampling_indices_path = (
                                    Path(dataset_folder)
                                    / dataset.__class__.name
                                    / "downsampling"
                                    / f"{file_id}_downsampling_{int(voxel_size * 100)}_cm_indices.npy"
                                )
                                downsampling_indices = np.load(downsampling_indices_path)
                                point_cloud = point_cloud.iloc[downsampling_indices]

                            invalid_instance_id = 0

                            target_instance_ids = point_cloud["instance_id"].to_numpy().astype(np.int64)
                            target_instance_ids[target_instance_ids == invalid_instance_id] = -1
                            target_instance_ids = make_labels_consecutive(
                                target_instance_ids, ignore_id=-1  # type: ignore[assignment]
                            )

                            predicted_instance_ids = point_cloud["instance_id_prediction"].to_numpy().astype(np.int64)
                            predicted_instance_ids[predicted_instance_ids == invalid_instance_id] = -1
                            predicted_instance_ids = make_labels_consecutive(
                                predicted_instance_ids, ignore_id=-1  # type: ignore[assignment]
                            )

                            detection_matching = detection_metrics_matching_method
                            seg_matching = segmentation_metrics_matching_method
                            (
                                metrics_i,
                                segmentation_metrics_per_instance,
                                segmentation_metrics_per_xy_partition,
                                segmentation_metrics_per_instance_per_xy_partition,
                                segmentation_metrics_per_z_partition,
                                segmentation_metrics_per_instance_per_z_partition,
                            ) = evaluate_instance_segmentation(
                                point_cloud.xyz(),
                                target_instance_ids,
                                predicted_instance_ids,
                                detection_metrics_matching_method=detection_matching,  # type: ignore[arg-type]
                                segmentation_metrics_matching_method=seg_matching,  # type: ignore[arg-type]
                                invalid_instance_id=-1,
                                min_precision_fp=-1,
                                num_partitions=10,
                            )

                            # overall metrics
                            metrics_i["Algorithm"] = algorithm_name
                            metrics_i[group_by] = group
                            metrics_i["File"] = file_id
                            metrics.append(metrics_i)
                            metrics_per_file.append(metrics_i)
                            metrics_per_file_per_instance.append(segmentation_metrics_per_instance)

                            # metrics per xy partition
                            segmentation_metrics_per_xy_partition["Algorithm"] = algorithm_name
                            segmentation_metrics_per_xy_partition[group_by] = group
                            segmentation_metrics_per_xy_partition["File"] = file_id
                            metrics_per_xy_partition.append(segmentation_metrics_per_xy_partition)

                            segmentation_metrics_per_instance_per_xy_partition["Algorithm"] = algorithm_name
                            segmentation_metrics_per_instance_per_xy_partition[group_by] = group
                            segmentation_metrics_per_instance_per_xy_partition["File"] = file_id
                            metrics_per_file_per_instance_per_xy_partition.append(
                                segmentation_metrics_per_instance_per_xy_partition
                            )

                            # metrics per z partition
                            segmentation_metrics_per_z_partition["Algorithm"] = algorithm_name
                            segmentation_metrics_per_z_partition[group_by] = group
                            segmentation_metrics_per_z_partition["File"] = file_id
                            metrics_per_z_partition.append(segmentation_metrics_per_z_partition)

                            segmentation_metrics_per_instance_per_z_partition["Algorithm"] = algorithm_name
                            segmentation_metrics_per_instance_per_z_partition[group_by] = group
                            segmentation_metrics_per_instance_per_z_partition["File"] = file_id
                            metrics_per_file_per_instance_per_z_partition.append(
                                segmentation_metrics_per_instance_per_z_partition
                            )

                    # compute total metrics
                    if len(metrics_per_file) > 0:
                        metrics_per_file_df = pd.concat(metrics_per_file)
                        metrics_per_file_per_instance_df = pd.concat(metrics_per_file_per_instance)

                        total_metrics = compute_total_metrics(
                            group_by,
                            metrics_per_file=metrics_per_file_df,
                            metrics_per_file_per_instance=metrics_per_file_per_instance_df,
                        )
                        metrics.append(total_metrics)

                        for metrics_per_file_per_instance_i, metrics_per_partition_i in [
                            (metrics_per_file_per_instance_per_xy_partition, metrics_per_xy_partition),
                            (metrics_per_file_per_instance_per_z_partition, metrics_per_z_partition),
                        ]:
                            total_metrics = compute_total_metrics(
                                group_by, metrics_per_file_per_instance=pd.concat(metrics_per_file_per_instance_i)
                            )
                            metrics_per_partition_i.append(total_metrics)

            for partition, metrics_j in [
                (None, metrics),
                ("xy", metrics_per_xy_partition),
                ("z", metrics_per_z_partition),
            ]:

                if len(metrics_j) > 0:
                    metrics_df = pd.concat(metrics_j)
                    ordered_columns = ["Algorithm", group_by, "File"]
                    for column in metrics_df.columns:
                        if column not in ordered_columns:
                            ordered_columns.append(column)
                    metrics_df = metrics_df[ordered_columns]
                    for column in metrics_df.columns:
                        if metrics_df[column].dtype in (np.float32, np.float64):
                            metrics_df[column] = np.round(metrics_df[column], 2)
                    metrics_df.rename({"DetectionF1Score": "DetectionFScore"}, axis=1, inplace=True)

                    file_prefix = "full"

                    if partition is not None:
                        file_prefix = f"{partition}_partition"

                    if voxel_size is not None:
                        output_file = (
                            Path(output_folder) / f"metrics_{group_by}_{file_prefix}_{int(voxel_size * 100)}_cm.csv"
                        )
                    else:
                        output_file = Path(output_folder) / f"metrics_{group_by}_{file_prefix}.csv"
                    output_file.parent.mkdir(exist_ok=True, parents=True)
                    metrics_df.to_csv(output_file, index=False)


if __name__ == "__main__":
    fire.Fire(compute_metrics)
