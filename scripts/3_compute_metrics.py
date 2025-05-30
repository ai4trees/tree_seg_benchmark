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


def group_metrics(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    per_file_metrics_folder: str,
    dataset_folder: str,
    output_folder: str,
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
    voxel_sizes: Union[float, List[float]] = -1,
    algorithms: Optional[
        List[
            Literal[
                "ForAINet",
                "Point2tree",
                "RayCloudTools",
                "SegmentAnyTree",
                "TreeLearn",
                "treeseg",
                "treeX (pointtree)",
                "treeX (R)",
            ]
        ]
    ] = None,
    datasets: Optional[
        List[Literal["ForInstance", "ForestSemantic", "LAUTx", "NIBIO_MLS", "TreeLearn", "WythamWoods"]]
    ] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
):
    """
    Computes the metrics per group for a given grouping criterion and saves them as CSV files.
    """

    if algorithms is not None:
        if isinstance(algorithms, str):
            algorithms = [algorithms]
    else:
        algorithms = [
            "ForAINet",
            "Point2tree",
            "RayCloudTools",
            "SegmentAnyTree",
            "TreeLearn",
            "treeseg",
            "treeX (R)",
            "treeX (pointtree)",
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

    dataset_dict = {
        "ForInstance": ForInstanceDataset(dataset_folder, subset=for_instance_subset),
        "ForestSemantic": ForestSemanticDataset(dataset_folder),
        "LAUTx": LautXDataset(dataset_folder),
        "NIBIO_MLS": NibioMlsDataset(dataset_folder, subset=nibio_mls_subset),
        "TreeLearn": TreeLearnDataset(dataset_folder),
        "WythamWoods": WythamWoodsDataset(dataset_folder),
    }

    if datasets is None:
        datasets_objects = list(dataset_dict.values())
    else:
        if isinstance(datasets, str):
            datasets = [datasets]
        datasets_objects = [dataset_dict[dataset_name] for dataset_name in datasets]

    evaluation_voxel_sizes: List[float] = []
    if isinstance(voxel_sizes, list):
        evaluation_voxel_sizes.extend(voxel_sizes)
    else:
        evaluation_voxel_sizes.append(voxel_sizes)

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

        for voxel_size in evaluation_voxel_sizes:
            print(
                "\n" + "-" * 60 + f"\nEvaluation with voxel size {voxel_size} m, grouped by {group_by}\n" + "-" * 60,
                "\n",
            )
            metrics: List[pd.DataFrame] = []
            metrics_per_xy_partition: List[pd.DataFrame] = []
            metrics_per_z_partition: List[pd.DataFrame] = []
            for algorithm in algorithms:
                print(f"Evaluate {algorithm}...")
                for group in groups:
                    metrics_per_file: List[pd.DataFrame] = []
                    metrics_per_file_per_instance: List[pd.DataFrame] = []
                    metrics_per_file_per_instance_per_xy_partition: List[pd.DataFrame] = []
                    metrics_per_file_per_instance_per_z_partition: List[pd.DataFrame] = []
                    print(f"    {group}")  # '└'  '├'

                    for dataset in datasets_objects:
                        dataset_name = dataset.__class__.name
                        for file_id, _ in dataset.files():
                            file_metadata = None
                            for metadata in dataset.metadata():
                                if metadata["File"] == file_id:
                                    file_metadata = metadata
                                    break
                            assert file_metadata is not None

                            if group_by == "Dataset" and dataset_name != group:
                                continue
                            if group_by != "Dataset" and file_metadata[group_by] != group:
                                continue

                            for file_prefix, metrics_list in [
                                ("full", metrics),
                                ("full", metrics_per_file),
                                ("per_instance", metrics_per_file_per_instance),
                                ("xy_partition", metrics_per_xy_partition),
                                ("xy_partition_per_instance", metrics_per_file_per_instance_per_xy_partition),
                                ("z_partition", metrics_per_z_partition),
                                ("z_partition_per_instance", metrics_per_file_per_instance_per_z_partition),
                            ]:
                                if voxel_size > 0:
                                    metrics_file_path = (
                                        Path(per_file_metrics_folder)
                                        / algorithm
                                        / (
                                            f"metrics_{group}_{file_id.replace('/', '_')}_{file_prefix}_"
                                            + f"{int(voxel_size * 100)}_cm.csv"
                                        )
                                    )
                                else:
                                    metrics_file_path = (
                                        Path(per_file_metrics_folder)
                                        / algorithm
                                        / f"metrics_{group}_{file_id.replace('/', '_')}_{file_prefix}.csv"
                                    )

                                if metrics_file_path.exists():
                                    metrics_i = pd.read_csv(metrics_file_path)
                                    metrics_list.append(metrics_i)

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
                            if len(metrics_per_file_per_instance_i) > 0:
                                total_metrics = compute_total_metrics(
                                    group_by, metrics_per_file_per_instance=pd.concat(metrics_per_file_per_instance_i)
                                )
                                metrics_per_partition_i.append(total_metrics)

            for file_prefix, metrics_j in [
                ("full", metrics),
                ("xy_partition", metrics_per_xy_partition),
                ("z_partition", metrics_per_z_partition),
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

                    if voxel_size is not None:
                        output_file = (
                            Path(output_folder) / f"metrics_{group_by}_{file_prefix}_{int(voxel_size * 100)}_cm.csv"
                        )
                    else:
                        output_file = Path(output_folder) / f"metrics_{group_by}_{file_prefix}.csv"
                    output_file.parent.mkdir(exist_ok=True, parents=True)
                    metrics_df.to_csv(output_file, index=False)


def compute_metrics_per_file(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    instance_segmentation_folder: str,
    dataset_folder: str,
    output_folder: str,
    *,
    voxel_sizes: Union[float, List[float]] = -1,
    subset: Literal["train", "val", "dev", "test"] = "test",
    detection_metrics_matching_method: Union[str, List[str]] = "panoptic_segmentation",
    segmentation_metrics_matching_method: Union[str, List[str]] = "for_ai_net_coverage",
    partition: Union[str, List[str]] = "full",
    exclude_unlabeled_false_positives: bool = True,
) -> None:
    """Computes the evaluation metrics for each dataset and algorithm."""

    algorithms = [
        ("for_ai_net", "ForAINet"),
        ("point2tree", "Point2tree"),
        ("raycloudtools", "RayCloudTools"),
        ("segment_any_tree", "SegmentAnyTree"),
        ("tree_learn", "TreeLearn"),
        ("treeseg", "treeseg"),
        ("tree_x_pointtree", "treeX (pointtree)"),
        ("tree_x_r", "treeX (R)"),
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

    evaluation_voxel_sizes: List[float] = []
    if isinstance(voxel_sizes, list):
        evaluation_voxel_sizes.extend(voxel_sizes)
    else:
        evaluation_voxel_sizes.append(voxel_sizes)

    if isinstance(partition, str):
        partitions = [partition]
    else:
        partitions = partition

    for voxel_size in evaluation_voxel_sizes:  # pylint: disable=too-many-nested-blocks
        if voxel_size > 0:
            resolution_str = f"voxel size {voxel_size} m"
        else:
            resolution_str = "full resolution"
        print("\n" + "-" * 60 + f"\nEvaluation with {resolution_str}\n" + "-" * 60, "\n")
        for algorithm, algorithm_name in algorithms:
            print(f"Evaluate {algorithm}...")

            for dataset in datasets:
                dataset_name = dataset.__class__.name
                print(f"    {dataset_name}")

                for file_id, _ in dataset.files():
                    file_metadata = None
                    for metadata in dataset.metadata():
                        if metadata["File"] == file_id:
                            file_metadata = metadata
                            break
                    assert file_metadata is not None

                    file_path = (
                        Path(instance_segmentation_folder) / algorithm / dataset.__class__.name / file_id
                    ).with_suffix(".laz")
                    if not file_path.exists():
                        continue
                    point_cloud = read(file_path)

                    if voxel_size > 0:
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

                    labeled_mask = None
                    if exclude_unlabeled_false_positives:
                        if "is_labeled" not in point_cloud:
                            raise ValueError(
                                "If exclude_unlabeled_false_positives is True, the point clouds must contain a column"
                                + " 'is_labeled'."
                            )
                        labeled_mask = point_cloud["is_labeled"].to_numpy().astype(bool)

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
                        min_precision_fp=0.5,
                        labeled_mask=labeled_mask,
                        num_partitions=10,
                        compute_partition_metrics="xy" in partitions or "z" in partitions,
                    )

                    for file_prefix, metrics_df in [
                        ("full", metrics_i),
                        ("per_instance", segmentation_metrics_per_instance),
                        ("xy_partition", segmentation_metrics_per_xy_partition),
                        ("xy_partition_per_instance", segmentation_metrics_per_instance_per_xy_partition),
                        ("z_partition", segmentation_metrics_per_z_partition),
                        ("z_partition_per_instance", segmentation_metrics_per_instance_per_z_partition),
                    ]:
                        if "partition" in file_prefix and metrics_df is None:
                            continue
                        metrics_df = cast(pd.DataFrame, metrics_df)
                        metrics_df["Algorithm"] = algorithm_name
                        metrics_df["Dataset"] = dataset_name
                        metrics_df["File"] = file_id
                        ordered_columns = ["Algorithm", "Dataset", "File"]
                        for column in metrics_df.columns:
                            if column not in ordered_columns:
                                ordered_columns.append(column)
                        metrics_df = metrics_df[ordered_columns]

                        if voxel_size > 0:
                            output_file = (
                                Path(output_folder)
                                / algorithm_name
                                / (
                                    f"metrics_{dataset_name}_{file_id.replace('/', '_')}_{file_prefix}_"
                                    + f"{int(voxel_size * 100)}_cm.csv"
                                )
                            )
                        else:
                            output_file = (
                                Path(output_folder)
                                / algorithm_name
                                / f"metrics_{dataset_name}_{file_id.replace('/', '_')}_{file_prefix}.csv"
                            )
                        output_file.parent.mkdir(exist_ok=True, parents=True)
                        metrics_df.to_csv(output_file, index=False)


def export_metrics_for_paper(grouped_metrics_folder: str, output_folder: str):
    """
    Exports metrics used in the paper as CSV file.
    """

    metrics_file_path = Path(grouped_metrics_folder) / "metrics_Dataset_full.csv"
    metrics = pd.read_csv(metrics_file_path)

    metrics_overview = metrics[metrics["File"] == "Total"]

    for algorithm in [
        "ForAINet",
        "Point2tree",
        "RayCloudTools",
        "SegmentAnyTree",
        "TreeLearn",
        "treeseg",
        "treeX (pointtree)",
        "treeX (R)",
    ]:
        dataset_metrics = metrics_overview[metrics_overview["Algorithm"] == algorithm].copy()
        dataset_metrics = dataset_metrics.dropna(subset=["Dataset"])
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("WythamWoods", r"Wytham\-Woods")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("ForestSemantic", r"Forest\-Semantic")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("NIBIO_MLS", r"NIBIO\-MLS")

        output_file_path = Path(output_folder) / f"dataset/{algorithm}.csv"
        output_file_path.parent.mkdir(exist_ok=True, parents=True)
        dataset_metrics.to_csv(output_file_path)


def export_computational_metrics(instance_segmentation_folder: str, output_folder: str) -> None:
    """
    Export metrics regarding the computational efficiency of the algorithms as a CSV file.
    """

    algorithms = [
        ("for_ai_net", "ForAINet"),
        ("point2tree", "Point2tree"),
        ("raycloudtools", "RayCloudTools"),
        ("segment_any_tree", "SegmentAnyTree"),
        ("tree_learn", "TreeLearn"),
        ("treeseg", "treeseg"),
        ("tree_x_pointtree", "treeX (pointtree)"),
        ("tree_x_r", "treeX (R)"),
    ]

    files = [
        ("ForInstance/RMIT, test", "ForInstance/RMIT/test_metrics.csv"),
        ("ForestSemantic, plot 1", "ForestSemantic/Plot_1_metrics.csv"),
        ("LAUTx, plot 1", "LAUTx/p1_metrics.csv"),
        (r"NBIO\_MLS, test, burum", "NIBIO_MLS/test/plot56_tile_-25_-25_metrics.csv"),
        ("TreeLearn, L1W", "TreeLearn/L1W_metrics.csv"),
        ("WythamWoods", "WythamWoods/wytham_metrics.csv"),
    ]

    Path(output_folder).mkdir(parents=True, exist_ok=True)

    for algorithm, algorithm_name in algorithms:
        print(f"Evaluate {algorithm}...")
        computational_metrics = []
        for file_name, file_path in files:
            metrics_file_path = Path(instance_segmentation_folder) / algorithm / file_path
            if not metrics_file_path.exists():
                continue

            metrics = pd.read_csv(metrics_file_path)
            metrics["Algorithm"] = algorithm_name
            metrics["File"] = file_name
            metrics.rename(
                {
                    "Wall Clock Time [s]": "WallClockTime",
                    "CPU Time [s]": "CPUTime",
                    "Maximum Resident Set Size [MB]": "MaxResidentSetSize",
                },
                axis=1,
                inplace=True,
            )
            metrics["MaxResidentSetSize"] = metrics["MaxResidentSetSize"] / 1000
            for column in ["WallClockTime", "CPUTime", "MaxResidentSetSize"]:
                metrics[column] = np.round(metrics[column], 2)
            computational_metrics.append(metrics)

        if len(computational_metrics) > 0:
            computational_metrics_df = pd.concat(computational_metrics)
            output_file_path = Path(output_folder) / f"{algorithm_name}.csv"
            computational_metrics_df.to_csv(output_file_path, index=False, sep=";")


if __name__ == "__main__":
    fire.Fire(
        {
            "compute_metrics_per_file": compute_metrics_per_file,
            "group_metrics": group_metrics,
            "export_metrics_for_paper": export_metrics_for_paper,
            "export_computational_metrics": export_computational_metrics,
        }
    )
