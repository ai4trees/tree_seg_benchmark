"""Script for computing the evaluation metrics for each dataset and algorithm."""  # pylint: disable=too-many-lines

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, cast

import fire
import inflection
import numpy as np
import numpy.typing as npt
import pandas as pd
from pointtorch import read
from pointtorch.operations.numpy import make_labels_consecutive, voxel_downsampling
from pointtree.evaluation import (
    match_instances,
    instance_detection_metrics,
    instance_segmentation_metrics,
    instance_segmentation_metrics_per_partition,
)


from tree_seg_benchmark.datasets import (
    Dataset,
    ForInstanceV1Dataset,
    ForInstanceV2Dataset,
    Forest3dDataset,
    ForestSemanticDataset,
    LautXDataset,
    LitchfieldDataset,
    NibioMlsDataset,
    OfentalDataset,
    RobsonCreekDataset,
    TreeLearnDataset,
    WythamWoodsDataset,
)


def _get_algorithms(algorithms: Optional[Union[str, List[str]]] = None) -> Tuple[List[str], Dict[str, str]]:
    """
    Returns:
        : Tuple of two elements:
            - List of names of the algorithms to be evaluated.
            - Dictionary mapping the short names of the algorithms to longer, more descriptive names.
    """
    if isinstance(algorithms, str):
        algorithms = [algorithms]

    if algorithms is None:
        algorithms = [
            "csp",
            "forest_former_3d",
            "for_ai_net",
            "point2tree",
            "raycloudtools",
            "segment_any_tree",
            "tls2trees",
            "treeiso",
            "treeiso_net_tls",
            "treeiso_net_uav",
            "tree_learn",
            "tree_x_pointtree_tls",
            "tree_x_pointtree_uls",
            "tree_x_r",
        ]

    algorithm_names = {
        "csp": "CspStandSegmentation",
        "forest_former_3d": "ForestFormer3D",
        "for_ai_net": "ForAINet",
        "point2tree": "Point2Tree",
        "pointtorch": "pointtorch",
        "raycloudtools": "RayCloudTools",
        "segment_any_tree": "SegmentAnyTree",
        "tls2trees": "TLS2trees",
        "treeiso": "treeiso",
        "treeiso_net_tls": "TreeisoNet (TLS)",
        "treeiso_net_uav": "TreeisoNet (ULS)",
        "tree_learn": "TreeLearn",
        "treeseg": "treeseg",
        "tree_x_pointtree": "treeX v2",
        "tree_x_pointtree_tls": "treeX v2 (TLS)",
        "tree_x_pointtree_uls": "treeX v2, (ULS)",
        "tree_x_pointtree_original": "treeX v2 (original preset)",
        "tree_x_r": "treeX v1",
    }

    return algorithms, algorithm_names


def _get_datasets(  # pylint: disable=too-many-branches
    dataset_folder: str,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
) -> Dict[str, Dataset]:
    """
    Returns:
        List of the dataset objects to be used for evluation.
    """

    if datasets is None:
        datasets = [
            "ForInstanceV1",
            "ForInstanceV2",
            "Forest3D",
            "ForestSemantic",
            "LAUTx",
            "Litchfield",
            "NIBIO_MLS",
            "Ofental",
            "RobsonCreek",
            "TreeLearn",
            "WythamWoodsBenchmarking",
        ]
    if isinstance(datasets, str):
        datasets = [datasets]

    for_instance_v1_subset: Literal["dev", "test", None] = None
    if subset == "test":
        for_instance_v1_subset = "test"
    elif subset is not None:
        for_instance_v1_subset = "dev"

    other_subset: Literal["train", "val", "test", None] = None
    if subset == "dev":
        other_subset = "val"
    elif subset is not None:
        other_subset = subset

    dataset_objects: Dict[str, Dataset] = {}

    if "ForInstanceV1" in datasets:
        dataset_objects["ForInstanceV1"] = ForInstanceV1Dataset(dataset_folder, subset=for_instance_v1_subset)
    if "ForInstanceV2" in datasets:
        dataset_objects["ForInstanceV2"] = ForInstanceV2Dataset(dataset_folder, subset=other_subset)
    if "Forest3D" in datasets:
        dataset_objects["Forest3D"] = Forest3dDataset(dataset_folder)
    if "ForestSemantic" in datasets:
        dataset_objects["ForestSemantic"] = ForestSemanticDataset(dataset_folder)
    if "LAUTx" in datasets:
        dataset_objects["LAUTx"] = LautXDataset(dataset_folder)
    if "Litchfield" in datasets:
        dataset_objects["Litchfield"] = LitchfieldDataset(dataset_folder, subset=other_subset)
    if "NIBIO_MLS" in datasets:
        dataset_objects["NIBIO_MLS"] = NibioMlsDataset(dataset_folder, subset=other_subset)
    if "Ofental" in datasets:
        dataset_objects["Ofental"] = OfentalDataset(dataset_folder, subset=other_subset)
    if "RobsonCreek" in datasets:
        dataset_objects["RobsonCreek"] = RobsonCreekDataset(dataset_folder, subset=other_subset)
    if "TreeLearn" in datasets:
        dataset_objects["TreeLearn"] = TreeLearnDataset(dataset_folder)
    if "WythamWoodsBenchmarking" in datasets:
        dataset_objects["WythamWoodsBenchmarking"] = WythamWoodsDataset(
            dataset_folder, version="benchmarking", subset=other_subset
        )
    if "WythamWoodsTreeLearn" in datasets:
        dataset_objects["WythamWoodsTreeLearn"] = WythamWoodsDataset(
            dataset_folder, version="tree_learn", subset=other_subset
        )

    return dataset_objects


def _get_voxel_sizes(voxel_sizes: Union[float, List[float]]) -> List[float]:
    """
    Returns:
        List of the downsampling voxel sizes for which to conduct the evaluation.
    """
    processed_voxel_sizes: List[float] = []
    if isinstance(voxel_sizes, (int, float)):
        processed_voxel_sizes.append(voxel_sizes)
    else:
        processed_voxel_sizes.extend(voxel_sizes)

    return processed_voxel_sizes


def _get_metrics_file_path(
    metrics_folder: Union[str, Path],
    matching_method: Optional[str],
    file_id: str,
    description: str,
    voxel_size: float,
    *,
    prefix: str = "metrics",
    suffix: str = "csv",
    algorithm: Optional[str] = None,
    dataset: Optional[str] = None,
    repetition_idx: Optional[int] = None,
) -> Path:
    """
    Returns:
        Path of the file in which the metrics for the given evaluation settings are stored.
    """
    if voxel_size > 0:
        resolution_str = f"_{int(voxel_size * 100)}_cm"
    else:
        resolution_str = ""
    if len(description) > 0:
        description = f"_{description}"

    if not isinstance(metrics_folder, Path):
        metrics_folder = Path(metrics_folder)

    if matching_method is not None:
        metrics_file_path = metrics_folder / matching_method
    else:
        metrics_file_path = metrics_folder

    if algorithm is not None:
        metrics_file_path = metrics_file_path / (
            f"{algorithm}-{repetition_idx}" if repetition_idx is not None else algorithm
        )

    if dataset is not None:
        file_name = f"{prefix}_{dataset}_{file_id.replace('/', '_')}{description}{resolution_str}.{suffix}"
    else:
        file_name = f"{prefix}_{file_id.replace('/', '_')}{description}{resolution_str}.{suffix}"

    return metrics_file_path / file_name


def _nanmean(values: npt.ArrayLike) -> float:
    values = np.asarray(values, dtype=float)
    return np.nanmean(values) if np.isfinite(values).any() else np.nan


def _rowwise_nanmean(values: npt.NDArray) -> npt.NDArray:
    values = np.asarray(values, dtype=float)
    means = np.full(values.shape[0], fill_value=np.nan, dtype=np.float64)
    valid_rows = np.isfinite(values).any(axis=1)
    means[valid_rows] = np.nanmean(values[valid_rows], axis=1)
    return means


def _safe_divide(
    numerator: Union[int, float, npt.NDArray], denominator: Union[int, float, npt.NDArray]
) -> Union[float, npt.NDArray]:
    numerator_array, denominator_array = np.broadcast_arrays(
        np.asarray(numerator, dtype=np.float64), np.asarray(denominator, dtype=np.float64)
    )
    result = np.full(numerator_array.shape, fill_value=np.nan, dtype=np.float64)
    np.divide(numerator_array, denominator_array, out=result, where=denominator_array != 0)

    if result.ndim == 0:
        return float(result)
    return result


def _semantic_class_prefix(class_name: str) -> str:
    return f"SemanticSegmentation{inflection.camelize(class_name)}"


def _update_semantic_segmentation_metrics_from_counts(metrics: Dict[str, Any], class_names: List[str]) -> None:
    ious: List[Any] = []
    precisions: List[Any] = []
    recalls: List[Any] = []
    f1_scores: List[Any] = []

    for class_name in class_names:
        prefix = _semantic_class_prefix(class_name)
        tp = metrics[f"{prefix}TP"]
        fp = metrics[f"{prefix}FP"]
        fn = metrics[f"{prefix}FN"]

        iou = _safe_divide(tp, tp + fp + fn)
        precision = _safe_divide(tp, tp + fp)
        recall = _safe_divide(tp, tp + fn)
        f1_score = _safe_divide(2 * tp, 2 * tp + fp + fn)

        metrics[f"{prefix}IoU"] = iou
        metrics[f"{prefix}Precision"] = precision
        metrics[f"{prefix}Recall"] = recall
        metrics[f"{prefix}F1Score"] = f1_score

        ious.append(iou)
        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1_score)

    metrics["SemanticSegmentationMeanIoU"] = np.nanmean(ious) if np.isfinite(ious).any() else np.nan
    metrics["SemanticSegmentationMeanPrecision"] = np.nanmean(precisions) if np.isfinite(precisions).any() else np.nan
    metrics["SemanticSegmentationMeanRecall"] = np.nanmean(recalls) if np.isfinite(recalls).any() else np.nan
    metrics["SemanticSegmentationMeanF1Score"] = np.nanmean(f1_scores) if np.isfinite(f1_scores).any() else np.nan


def _compute_semantic_segmentation_metrics(
    target: npt.NDArray,
    prediction: npt.NDArray,
    class_to_id: Dict[str, int],
    *,
    labeled_mask: Optional[npt.NDArray] = None,
) -> Dict[str, Any]:
    if labeled_mask is None:
        labeled_mask = np.ones(len(target), dtype=bool)
    else:
        labeled_mask = labeled_mask.astype(bool)

    target = target[labeled_mask]
    prediction = prediction[labeled_mask]

    metrics: Dict[str, Any] = {}
    class_names = list(class_to_id.keys())

    for class_name, class_id in class_to_id.items():
        prefix = _semantic_class_prefix(class_name)
        target_mask = target == class_id
        prediction_mask = prediction == class_id

        metrics[f"{prefix}TP"] = int(np.logical_and(target_mask, prediction_mask).sum())
        metrics[f"{prefix}FP"] = int(np.logical_and(~target_mask, prediction_mask).sum())
        metrics[f"{prefix}FN"] = int(np.logical_and(target_mask, ~prediction_mask).sum())

    _update_semantic_segmentation_metrics_from_counts(metrics, class_names)
    return metrics


def drop_duplicate_files(
    metrics_df: pd.DataFrame,
    drop_for_instance_duplicates: bool = True,
    drop_nibio_mls_duplicates: bool = True,
    verbose: bool = False,
):
    """
    Some point clouds are included in multiple datasets (the FOR-instance V2 dataset overlaps with the FOR-instance V1
    and the NIBIO MLS datasets). This method filters the input dataframe so that only one entry is kept for point clouds
    occuring in multiple datasets. If :code:`drop_for_instance_duplicates` is set to :code:`True`, for files that are
    included in FOR-instance V1 and FOR-instance V2, only the results from FOR-instance V1 are kept. The
    FOR-instance V1 variants contain some unlabeled trees at the borders and are therefore considered more interesting
    and more challenging for the benchmarking. If :code:`drop_nibio_mls_duplicates``is :code:`True`, the results for the
    plots "burum2", "plot56", "plot57", "plot82", and "plot107" from the NIBIO MLS dataset are removed because these
    files are included in the training set of the FOR-instance V2 dataset and using them for evaluation would be a data
    leakage.

    The total metrics computed for the individual datasets are not updated by this method and still contain the results
    of the duplicate files afterwards.

    Args:
        metrics_df: Metrics dataframe to be filtered.
        drop_for_instance_duplicates: Whether duplicate results for files included in FOR-instance V1 and FOR-instance
            V2 should be filtered. Defaults to :code:`True`.
        drop_nibio_mls_duplicates: Whether results for files included in the NIBIO MLS test set and the FOR-instance V2
            training set should be filtered. Defaults to :code:`True`.
        verbose: Whether filtering results should be logged. Defaults to :code:`False`.
    """

    metrics_df = metrics_df.copy()
    if drop_for_instance_duplicates and ("ForInstanceV2" in metrics_df["Dataset"].unique()):
        # drop duplicate files that are included both in ForInstanceV1 and ForInstanceV2
        duplicate_subsets = ["CULS", "NIBIO", "RMIT", "SCION", "TUWIEN"]
        duplicate_files = []
        for _, file_info in metrics_df.iterrows():
            if file_info["Dataset"] == "ForInstanceV2" and file_info["File"] != "Total":
                # needed for the following extraction of the subset name
                file_name = file_info["File"].replace("NIBIO_MLS", "NIBIO-MLS")
                file_subset = file_name.split("/", maxsplit=1)[1].split("_", maxsplit=1)[0]
                if file_subset in duplicate_subsets:
                    duplicate_files.append(file_info["File"])
        duplicate_files = np.unique(duplicate_files)  # type: ignore[assignment]
        if verbose:
            print(f"Drop {len(duplicate_files)} duplicate files from FOR-instance V2 dataset.")
        metrics_df = metrics_df[
            np.logical_or(metrics_df["Dataset"] != "ForInstanceV2", ~metrics_df["File"].isin(duplicate_files))
        ].copy()

    if drop_nibio_mls_duplicates and "NIBIO_MLS" in metrics_df["Dataset"].unique():
        # drop duplicate files that are included both in NIBIO_MLS and ForInstanceV2
        duplicate_plots = ["burum2", "plot56", "plot57", "plot82", "plot107"]
        duplicate_files = []
        for _, file_info in metrics_df.iterrows():
            if file_info["Dataset"] == "NIBIO_MLS" and file_info["File"] != "Total":
                file_plot = file_info["File"].split("/", maxsplit=1)[1].split("_", maxsplit=1)[0]
                if file_plot in duplicate_plots:
                    duplicate_files.append(file_info["File"])
        duplicate_files = np.unique(duplicate_files)  # type: ignore[assignment]
        if verbose:
            print(f"Drop {len(duplicate_files)} duplicate files from NIBIO MLS dataset.")
        metrics_df = metrics_df[
            np.logical_or(metrics_df["Dataset"] != "NIBIO_MLS", ~metrics_df["File"].isin(duplicate_files))
        ].copy()

    return metrics_df


def compute_total_metrics(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    group_by: str,
    *,
    metrics_per_file: Optional[pd.DataFrame] = None,
    metrics_per_file_per_instance: Optional[pd.DataFrame] = None,
    average_semantic_segmentation_metrics: Literal["global", "per_point_cloud"] = "global",
    average_detection_metrics: Literal["global", "per_point_cloud"] = "global",
    average_segmentation_metrics: Literal["global", "per_point_cloud"] = "global",
) -> pd.DataFrame:
    """
    Computes the total per-group metrics, aggregating the results of all files.
    """

    if metrics_per_file is None and metrics_per_file_per_instance is None:
        raise ValueError("Either metrics_per_file and metrics_per_file_per_instance must not be None.")
    if average_semantic_segmentation_metrics not in ["global", "per_point_cloud"]:
        raise ValueError(f"Invalid semantic segmentation averaging mode: {average_semantic_segmentation_metrics}.")
    if average_detection_metrics not in ["global", "per_point_cloud"]:
        raise ValueError(f"Invalid detection averaging mode: {average_detection_metrics}.")
    if average_segmentation_metrics not in ["global", "per_point_cloud"]:
        raise ValueError(f"Invalid segmentation averaging mode: {average_segmentation_metrics}.")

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

    metrics_df = metrics_per_file if metrics_per_file is not None else metrics_per_file_per_instance
    metrics_df = cast(pd.DataFrame, metrics_df)

    if metrics_per_file is not None:
        metrics_per_file = drop_duplicate_files(metrics_df, drop_for_instance_duplicates=group_by != "Dataset")
    if metrics_per_file_per_instance is not None:
        metrics_per_file_per_instance = drop_duplicate_files(
            metrics_per_file_per_instance, drop_for_instance_duplicates=group_by != "Dataset"
        )

    def _point_cloud_columns(df: pd.DataFrame) -> List[str]:
        columns = ["File"]
        if "Dataset" in df.columns:
            columns.insert(0, "Dataset")
        return columns

    total_metrics["File"] = "Total"

    if (
        metrics_per_file is not None
        and "DetectionTP" in metrics_per_file.columns
        and "DetectionFP" in metrics_per_file.columns
        and "DetectionFN" in metrics_per_file.columns
    ):
        tp = metrics_per_file["DetectionTP"].to_numpy().sum()
        fp = metrics_per_file["DetectionFP"].to_numpy().sum()
        fn = metrics_per_file["DetectionFN"].to_numpy().sum()

        total_metrics["DetectionTP"] = tp
        total_metrics["DetectionFP"] = fp
        total_metrics["DetectionFN"] = fn

        if average_detection_metrics == "global":
            total_metrics["DetectionPrecision"] = _safe_divide(tp, tp + fp)
            total_metrics["DetectionCommissionError"] = _safe_divide(fp, tp + fp)
            total_metrics["DetectionRecall"] = _safe_divide(tp, tp + fn)
            total_metrics["DetectionOmissionError"] = _safe_divide(fn, tp + fn)
            total_metrics["DetectionF1Score"] = _safe_divide(2 * tp, 2 * tp + fn + fp)
        else:
            detection_metrics_per_file = (
                metrics_per_file[_point_cloud_columns(metrics_per_file) + ["DetectionTP", "DetectionFP", "DetectionFN"]]
                .groupby(_point_cloud_columns(metrics_per_file), dropna=False, as_index=False)
                .sum()
            )
            detection_tp_per_file = detection_metrics_per_file["DetectionTP"].to_numpy()
            detection_fp_per_file = detection_metrics_per_file["DetectionFP"].to_numpy()
            detection_fn_per_file = detection_metrics_per_file["DetectionFN"].to_numpy()

            total_metrics["DetectionPrecision"] = _nanmean(
                _safe_divide(detection_tp_per_file, detection_tp_per_file + detection_fp_per_file)
            )
            total_metrics["DetectionCommissionError"] = _nanmean(
                _safe_divide(detection_fp_per_file, detection_tp_per_file + detection_fp_per_file)
            )
            total_metrics["DetectionRecall"] = _nanmean(
                _safe_divide(detection_tp_per_file, detection_tp_per_file + detection_fn_per_file)
            )
            total_metrics["DetectionOmissionError"] = _nanmean(
                _safe_divide(detection_fn_per_file, detection_tp_per_file + detection_fn_per_file)
            )
            total_metrics["DetectionF1Score"] = _nanmean(
                _safe_divide(
                    2 * detection_tp_per_file,
                    2 * detection_tp_per_file + detection_fn_per_file + detection_fp_per_file,
                )
            )

    semantic_tp_columns = []
    if metrics_per_file is not None:
        semantic_tp_columns = [
            column
            for column in metrics_per_file.columns
            if column.startswith("SemanticSegmentation") and column.endswith("TP")
        ]

    if metrics_per_file is not None and len(semantic_tp_columns) > 0:
        semantic_class_names = [
            column.removeprefix("SemanticSegmentation").removesuffix("TP") for column in semantic_tp_columns
        ]
        if average_semantic_segmentation_metrics == "global":
            for class_name in semantic_class_names:
                prefix = f"SemanticSegmentation{class_name}"
                for suffix in ["TP", "FP", "FN"]:
                    column = f"{prefix}{suffix}"
                    if column not in metrics_per_file.columns:
                        raise ValueError(f"Missing semantic segmentation count column: {column}.")
                    total_metrics[column] = int(np.nansum(metrics_per_file[column].to_numpy()))
            _update_semantic_segmentation_metrics_from_counts(total_metrics, semantic_class_names)
        else:
            semantic_count_columns = []
            for class_name in semantic_class_names:
                prefix = f"SemanticSegmentation{class_name}"
                for suffix in ["TP", "FP", "FN"]:
                    column = f"{prefix}{suffix}"
                    if column not in metrics_per_file.columns:
                        raise ValueError(f"Missing semantic segmentation count column: {column}.")
                    semantic_count_columns.append(column)

            semantic_metrics_per_file = (
                metrics_per_file[_point_cloud_columns(metrics_per_file) + semantic_count_columns]
                .groupby(_point_cloud_columns(metrics_per_file), dropna=False, as_index=False)
                .sum()
            )

            iou_per_class = []
            precision_per_class = []
            recall_per_class = []
            f1_score_per_class = []

            for class_name in semantic_class_names:
                prefix = f"SemanticSegmentation{class_name}"
                tp_per_file = semantic_metrics_per_file[f"{prefix}TP"].to_numpy()
                fp_per_file = semantic_metrics_per_file[f"{prefix}FP"].to_numpy()
                fn_per_file = semantic_metrics_per_file[f"{prefix}FN"].to_numpy()

                total_metrics[f"{prefix}TP"] = int(tp_per_file.sum())
                total_metrics[f"{prefix}FP"] = int(fp_per_file.sum())
                total_metrics[f"{prefix}FN"] = int(fn_per_file.sum())

                iou = _safe_divide(tp_per_file, tp_per_file + fp_per_file + fn_per_file)
                precision = _safe_divide(tp_per_file, tp_per_file + fp_per_file)
                recall = _safe_divide(tp_per_file, tp_per_file + fn_per_file)
                f1_score = _safe_divide(2 * tp_per_file, 2 * tp_per_file + fp_per_file + fn_per_file)

                total_metrics[f"{prefix}IoU"] = _nanmean(iou)
                total_metrics[f"{prefix}Precision"] = _nanmean(precision)
                total_metrics[f"{prefix}Recall"] = _nanmean(recall)
                total_metrics[f"{prefix}F1Score"] = _nanmean(f1_score)

                iou_per_class.append(iou)
                precision_per_class.append(precision)
                recall_per_class.append(recall)
                f1_score_per_class.append(f1_score)

            total_metrics["SemanticSegmentationMeanIoU"] = _nanmean(_rowwise_nanmean(np.column_stack(iou_per_class)))
            total_metrics["SemanticSegmentationMeanPrecision"] = _nanmean(
                _rowwise_nanmean(np.column_stack(precision_per_class))
            )
            total_metrics["SemanticSegmentationMeanRecall"] = _nanmean(
                _rowwise_nanmean(np.column_stack(recall_per_class))
            )
            total_metrics["SemanticSegmentationMeanF1Score"] = _nanmean(
                _rowwise_nanmean(np.column_stack(f1_score_per_class))
            )

    if metrics_per_file_per_instance is not None:
        segmentation_metric_columns = [
            column
            for column in ["SegmentationIoU", "SegmentationPrecision", "SegmentationRecall"]
            if column in metrics_per_file_per_instance.columns
        ]
        segmentation_output_names = {
            "SegmentationIoU": "SegmentationMeanIoU",
            "SegmentationPrecision": "SegmentationMeanPrecision",
            "SegmentationRecall": "SegmentationMeanRecall",
        }

        if average_segmentation_metrics == "global":
            for column in segmentation_metric_columns:
                total_metrics[segmentation_output_names[column]] = _nanmean(
                    metrics_per_file_per_instance[column].to_numpy()
                )
        else:
            segmentation_metrics_per_file = (
                metrics_per_file_per_instance[
                    _point_cloud_columns(metrics_per_file_per_instance) + segmentation_metric_columns
                ]
                .groupby(_point_cloud_columns(metrics_per_file_per_instance), dropna=False, as_index=False)
                .agg({column: "mean" for column in segmentation_metric_columns})
            )
            for column in segmentation_metric_columns:
                total_metrics[segmentation_output_names[column]] = _nanmean(
                    segmentation_metrics_per_file[column].to_numpy()
                )

    return pd.DataFrame([total_metrics])


def group_metrics(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements,too-many-arguments
    dataset_folder: str,
    per_file_metrics_folder: str,
    output_folder: str,
    *,
    group_by: Literal[
        "All",
        "Dataset",
        "Platform",
        "Season",
        "ForestType",
        "StandDevelopmentStage",
        "Stratification",
        "Canopy",
        "Understorey",
        "TrainingData",
    ] = "Dataset",
    algorithms: Optional[Union[str, List[str]]] = None,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    voxel_sizes: Union[float, List[float]] = -1,
    detection_metrics_matching_methods: Union[str, List[str]] = "panoptic_segmentation",
    segmentation_metrics_matching_methods: Union[str, List[str]] = "for_ai_net_coverage",
    partitions: Union[str, List[str]] = "full",
    num_repetitions: int = 1,
    decimals: Optional[int] = None,
    exclude_duplicate_files: bool = True,
    compute_semantic_segmentation_metrics: bool = False,
    average_semantic_segmentation_metrics: Literal["global", "per_point_cloud"] = "global",
    average_detection_metrics: Literal["global", "per_point_cloud"] = "global",
    average_segmentation_metrics: Literal["global", "per_point_cloud"] = "global",
    semantic_segmentation_suffixes: Optional[List[str]] = None,
):
    """
    Computes the metrics per group for a given grouping criterion and saves them as CSV files.
    """
    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)
    datasets_objects = _get_datasets(dataset_folder, datasets=datasets, subset=subset)
    evaluation_voxel_sizes = _get_voxel_sizes(voxel_sizes=voxel_sizes)

    if isinstance(detection_metrics_matching_methods, str):
        detection_metrics_matching_methods = [detection_metrics_matching_methods]

    if isinstance(segmentation_metrics_matching_methods, str):
        segmentation_metrics_matching_methods = [segmentation_metrics_matching_methods]
    seg_metrics_matching_methods = segmentation_metrics_matching_methods

    if isinstance(partitions, str):
        partitions = [partitions]

    groupings: List[
        Literal[
            "Dataset",
            "Platform",
            "Season",
            "ForestType",
            "StandDevelopmentStage",
            "Stratification",
            "Canopy",
            "Understorey",
            "TrainingData",
        ]
    ]
    if group_by == "All":
        groupings = [
            "Dataset",
            "Platform",
            "Season",
            "ForestType",
            "StandDevelopmentStage",
            "Stratification",
            "Canopy",
            "Understorey",
            "TrainingData",
        ]
    else:
        groupings = [group_by]

    for group_by in groupings:  # pylint: disable=redefined-argument-from-local,too-many-nested-blocks
        groups = []

        if group_by == "Dataset":
            groups = [
                "ForInstanceV1",
                "ForInstanceV2",
                "Forest3D",
                "ForestSemantic",
                "LAUTx",
                "Litchfield",
                "NIBIO_MLS",
                "Ofental",
                "RobsonCreek",
                "TreeLearn",
                "WythamWoodsBenchmarking",
                "WythamWoodsTreeLearn",
            ]
        elif group_by == "Platform":
            groups = ["TLS", "PLS", "ULS"]
        elif group_by == "Season":
            groups = ["leaf-on", "leaf-off"]
        elif group_by == "ForestType":
            groups = ["coniferous", "deciduous", "mixed", "tropical"]
        elif group_by == "StandDevelopmentStage":
            groups = ["pole stand", "timber stand", "mature stand", "overmature stand"]
        elif group_by == "Stratification":
            groups = ["single-layered", "two-layered", "selection-forest-like"]
        elif group_by == "Canopy":
            groups = ["open", "light", "light with gaps", "dense", "dense with openings", "dense with gaps"]
        elif group_by == "Understorey":
            groups = ["absent", "sparse", "moderate", "dense"]
        elif group_by == "TrainingData":
            groups = ["training", "non-training"]
        else:
            raise ValueError(f"Invalid grouping: {group_by}.")

        training_data = {
            "csp": [],
            "for_ai_net": ["ForInstanceV1"],
            "forest_former_3d": ["ForInstanceV2"],
            "point2tree": ["NIBIO_MLS"],
            "raycloudtools": [],
            "segment_any_tree": ["ForInstanceV1", "NIBIO_MLS"],
            "tls2trees": ["WythamWoodsTreeLearn", "WythamWoodsBenchmarking"],
            "tree_learn": ["ForInstanceV1"],
            "treeiso": ["ForestSemantic"],
            "treeiso_net_tls": ["ForestSemantic"],
            "treeiso_net_uav": ["ForInstanceV1"],
            "tree_x_r": ["LAUTx"],
            "tree_x_pointtree_tls": ["LAUTx"],
            "tree_x_pointtree_uls": ["ForInstanceV1"],
        }

        for voxel_size in evaluation_voxel_sizes:
            print(
                "\n" + "-" * 60 + f"\nEvaluation with voxel size {voxel_size} m, grouped by {group_by}\n" + "-" * 60,
                "\n",
            )
            detection_metrics: Dict[str, List[pd.DataFrame]] = {m: [] for m in detection_metrics_matching_methods}
            semantic_metrics: List[pd.DataFrame] = []
            seg_metrics: Dict[str, List[pd.DataFrame]] = {m: [] for m in segmentation_metrics_matching_methods}
            seg_metrics_per_instance: Dict[str, List[pd.DataFrame]] = {
                m: [] for m in segmentation_metrics_matching_methods
            }
            seg_metrics_per_xy_partition: Dict[str, List[pd.DataFrame]] = {m: [] for m in seg_metrics_matching_methods}
            seg_metrics_per_z_partition: Dict[str, List[pd.DataFrame]] = {m: [] for m in seg_metrics_matching_methods}
            for algorithm in algorithms:
                algorithm_name = algorithm_names.get(algorithm, algorithm)

                print(f"Evaluate {algorithm}...")
                for group in groups:
                    detection_metrics_per_file: Dict[str, List[pd.DataFrame]] = {
                        m: [] for m in detection_metrics_matching_methods
                    }
                    semantic_metrics_per_file: List[pd.DataFrame] = []
                    seg_metrics_per_file: Dict[str, List[pd.DataFrame]] = {m: [] for m in seg_metrics_matching_methods}
                    seg_metrics_per_file_per_instance: Dict[str, List[pd.DataFrame]] = {
                        m: [] for m in seg_metrics_matching_methods
                    }
                    seg_metrics_per_file_per_instance_per_xy_partition: Dict[str, List[pd.DataFrame]] = {
                        m: [] for m in seg_metrics_matching_methods
                    }
                    seg_metrics_per_file_per_instance_per_z_partition: Dict[str, List[pd.DataFrame]] = {
                        m: [] for m in seg_metrics_matching_methods
                    }

                    is_first_in_group = True
                    for dataset_id, dataset in datasets_objects.items():
                        if group_by == "Dataset" and dataset_id != group:
                            continue

                        for file_id, _ in dataset.files():
                            file_metadata: Dict[str, Any]
                            file_metadata = dataset.metadata(file_id)[file_id]  # type: ignore[assignment]

                            if (
                                group_by not in ["Dataset", "TrainingData"]
                                and str(file_metadata[group_by]) not in groups
                            ):
                                raise ValueError(f"Found invalid group: {file_metadata[group_by]}.")

                            if group_by not in ["Dataset", "TrainingData"] and file_metadata[group_by] != group:
                                continue

                            if group_by == "TrainingData":
                                is_training_file = dataset_id in training_data[algorithm]

                                if dataset_id == "ForInstanceV1" and "ForInstanceV2" in training_data[algorithm]:
                                    is_training_file = True
                                if dataset_id == "NIBIO_MLS" and "ForInstanceV2" in training_data[algorithm]:
                                    file_plot = file_id.split("/", maxsplit=1)[1].split("_", maxsplit=1)[0]
                                    if file_plot in ["burum2", "plot56", "plot57", "plot82", "plot107"]:
                                        is_training_file = True

                                if group == "training" and not is_training_file:
                                    continue
                                if group == "non-training" and is_training_file:
                                    continue

                            if is_first_in_group:
                                print(f"    {group}")
                                is_first_in_group = False

                            for repetition_idx in range(num_repetitions):
                                for matching_method in detection_metrics_matching_methods:
                                    path_args: Dict[str, Any] = {
                                        "metrics_folder": Path(per_file_metrics_folder) / "instance_detection",
                                        "matching_method": matching_method,
                                        "algorithm": algorithm,
                                        "dataset": dataset_id,
                                        "file_id": file_id,
                                        "description": "",
                                        "voxel_size": voxel_size,
                                        "repetition_idx": repetition_idx,
                                    }
                                    metrics_file_path = _get_metrics_file_path(**path_args)
                                    if num_repetitions == 1 and not metrics_file_path.exists():
                                        path_args["repetition_idx"] = None
                                        metrics_file_path = _get_metrics_file_path(**path_args)
                                    current_metrics = pd.read_csv(metrics_file_path)
                                    if group_by != "Dataset":
                                        current_metrics[group_by] = group
                                    if "Repetition" not in current_metrics:
                                        current_metrics["Repetition"] = 0
                                    detection_metrics[matching_method].append(current_metrics)
                                    detection_metrics_per_file[matching_method].append(current_metrics)

                                if compute_semantic_segmentation_metrics:
                                    suffixes = (
                                        semantic_segmentation_suffixes
                                        if semantic_segmentation_suffixes is not None
                                        else [""]
                                    )

                                    for suffix in suffixes:
                                        path_args = {
                                            "metrics_folder": Path(per_file_metrics_folder) / "semantic_segmentation",
                                            "matching_method": None,
                                            "algorithm": f"{algorithm}_{suffix}" if suffix != "" else algorithm,
                                            "dataset": dataset_id,
                                            "file_id": file_id,
                                            "description": "",
                                            "voxel_size": voxel_size,
                                            "repetition_idx": repetition_idx,
                                        }
                                        metrics_file_path = _get_metrics_file_path(**path_args)
                                        if num_repetitions == 1 and not metrics_file_path.exists():
                                            path_args["repetition_idx"] = None
                                            metrics_file_path = _get_metrics_file_path(**path_args)

                                        if suffix != "" and not metrics_file_path.exists():
                                            continue

                                        current_metrics = pd.read_csv(metrics_file_path)
                                        if group_by != "Dataset":
                                            current_metrics[group_by] = group
                                        if "Repetition" not in current_metrics:
                                            current_metrics["Repetition"] = 0
                                        semantic_metrics.append(current_metrics)
                                        semantic_metrics_per_file.append(current_metrics)

                                for matching_method in segmentation_metrics_matching_methods:
                                    for description, metrics_dict in [
                                        ("", seg_metrics),
                                        ("", seg_metrics_per_file),
                                        ("per_instance", seg_metrics_per_instance),
                                        ("per_instance", seg_metrics_per_file_per_instance),
                                        ("xy_partition", seg_metrics_per_xy_partition),
                                        (
                                            "xy_partition_per_instance",
                                            seg_metrics_per_file_per_instance_per_xy_partition,
                                        ),
                                        ("z_partition", seg_metrics_per_z_partition),
                                        ("z_partition_per_instance", seg_metrics_per_file_per_instance_per_z_partition),
                                    ]:
                                        if description == "" and "full" not in partitions:
                                            continue
                                        if "xy_partition" in description and "xy" not in partitions:
                                            continue
                                        if "z_partition" in description and "z" not in partitions:
                                            continue

                                        path_args = {
                                            "metrics_folder": Path(per_file_metrics_folder) / "instance_segmentation",
                                            "matching_method": matching_method,
                                            "algorithm": algorithm,
                                            "dataset": dataset_id,
                                            "file_id": file_id,
                                            "description": description,
                                            "voxel_size": voxel_size,
                                            "repetition_idx": repetition_idx,
                                        }

                                        metrics_file_path = _get_metrics_file_path(**path_args)

                                        if num_repetitions == 1 and not metrics_file_path.exists():
                                            path_args["repetition_idx"] = None
                                            metrics_file_path = _get_metrics_file_path(**path_args)

                                        current_metrics = pd.read_csv(metrics_file_path)
                                        if group_by != "Dataset":
                                            current_metrics[group_by] = group
                                        if "Repetition" not in current_metrics:
                                            current_metrics["Repetition"] = 0
                                        metrics_dict[matching_method].append(current_metrics)

                    for matching_method in detection_metrics_matching_methods:
                        if len(detection_metrics_per_file[matching_method]) > 0:
                            metrics_per_file_df = pd.concat(detection_metrics_per_file[matching_method])

                            for repetition_idx in range(num_repetitions):
                                current_metrics = metrics_per_file_df[
                                    metrics_per_file_df["Repetition"] == repetition_idx
                                ]

                                total_metrics = compute_total_metrics(
                                    group_by,
                                    metrics_per_file=current_metrics,
                                    average_detection_metrics=average_detection_metrics,
                                )
                                total_metrics["Repetition"] = repetition_idx
                                detection_metrics[matching_method].append(total_metrics)

                    if compute_semantic_segmentation_metrics:
                        if len(semantic_metrics_per_file) > 0:
                            metrics_per_file_df = pd.concat(semantic_metrics_per_file)

                            suffixes = (
                                semantic_segmentation_suffixes if semantic_segmentation_suffixes is not None else [""]
                            )
                            for suffix in suffixes:

                                for repetition_idx in range(num_repetitions):
                                    current_metrics = metrics_per_file_df[
                                        metrics_per_file_df["Repetition"] == repetition_idx
                                    ]
                                    current_metrics = current_metrics[
                                        current_metrics["Algorithm"]
                                        == (f"{algorithm_name}_{suffix}" if suffix != "" else algorithm_name)
                                    ]

                                    if len(current_metrics) == 0:
                                        continue

                                    total_metrics = compute_total_metrics(
                                        group_by,
                                        metrics_per_file=current_metrics,
                                        average_semantic_segmentation_metrics=average_semantic_segmentation_metrics,
                                    )
                                    total_metrics["Repetition"] = repetition_idx
                                    semantic_metrics.append(total_metrics)

                    for matching_method in segmentation_metrics_matching_methods:
                        if len(seg_metrics_per_file[matching_method]) > 0:

                            metrics_per_file_df = pd.concat(seg_metrics_per_file[matching_method])
                            seg_metrics_per_file_per_instance[matching_method] = [
                                x for x in seg_metrics_per_file_per_instance[matching_method] if len(x) > 0
                            ]
                            metrics_per_file_per_instance_df = pd.concat(
                                seg_metrics_per_file_per_instance[matching_method]
                            )

                            for repetition_idx in range(num_repetitions):
                                current_metrics_per_file = metrics_per_file_df[
                                    metrics_per_file_df["Repetition"] == repetition_idx
                                ]
                                current_metrics_per_file_per_instance = metrics_per_file_per_instance_df[
                                    metrics_per_file_per_instance_df["Repetition"] == repetition_idx
                                ]

                                total_metrics = compute_total_metrics(
                                    group_by,
                                    metrics_per_file=current_metrics_per_file,
                                    metrics_per_file_per_instance=current_metrics_per_file_per_instance,
                                    average_segmentation_metrics=average_segmentation_metrics,
                                )
                                total_metrics["Repetition"] = repetition_idx
                                seg_metrics[matching_method].append(total_metrics)

                        for metrics_per_file_per_instance_i, metrics_per_partition_i in [
                            (seg_metrics_per_file_per_instance_per_xy_partition, seg_metrics_per_xy_partition),
                            (seg_metrics_per_file_per_instance_per_z_partition, seg_metrics_per_z_partition),
                        ]:
                            if len(metrics_per_file_per_instance_i[matching_method]) > 0:
                                for repetition_idx in range(num_repetitions):
                                    current_metrics = pd.concat(metrics_per_file_per_instance_i[matching_method])
                                    current_metrics = current_metrics[current_metrics["Repetition"] == repetition_idx]
                                    total_metrics = compute_total_metrics(
                                        group_by,
                                        metrics_per_file_per_instance=current_metrics,
                                        average_segmentation_metrics=average_segmentation_metrics,
                                    )
                                    total_metrics["Repetition"] = repetition_idx
                                    metrics_per_partition_i[matching_method].append(total_metrics)

            # semantic segmentation metrics are not split by matching method, which is represented by the key None
            metric_groups: List[Tuple[str, str, Dict[Any, List[pd.DataFrame]]]] = [
                ("instance_detection", "", detection_metrics),
                ("semantic_segmentation", "", {None: semantic_metrics}),
                ("instance_segmentation", "", seg_metrics),
                ("instance_segmentation", "xy_partition", seg_metrics_per_xy_partition),
                ("instance_segmentation", "z_partition", seg_metrics_per_z_partition),
                ("instance_segmentation", "per_instance", seg_metrics_per_instance),
            ]
            for metric_type, description, metrics_per_method in metric_groups:
                for matching_method, metrics_dfs in metrics_per_method.items():
                    if len(metrics_dfs) > 0:
                        metrics_df: pd.DataFrame = pd.concat(metrics_dfs)
                        ordered_columns = ["Algorithm", group_by, "File", "Repetition"]
                        for column in metrics_df.columns:
                            if column not in ordered_columns:
                                ordered_columns.append(column)
                        metrics_df = metrics_df[ordered_columns]
                        if decimals is not None:
                            for column in metrics_df.columns:
                                if metrics_df[column].dtype in (np.float32, np.float64):
                                    metrics_df[column] = np.round(metrics_df[column], decimals)

                        description_str = f"_{description}" if len(description) > 0 else ""
                        if voxel_size > 0:
                            file_name = f"metrics_{group_by}{description_str}_{int(voxel_size * 100)}_cm.csv"
                        else:
                            file_name = f"metrics_{group_by}{description_str}.csv"
                        if matching_method is not None:
                            output_file = Path(output_folder) / metric_type / matching_method / file_name
                        else:
                            output_file = Path(output_folder) / metric_type / file_name
                        output_file.parent.mkdir(exist_ok=True, parents=True)
                        if exclude_duplicate_files:
                            metrics_df = drop_duplicate_files(metrics_df, verbose=True)
                        metrics_df.to_csv(output_file, index=False)


def compute_metrics_per_file(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches,too-many-arguments
    dataset_folder: str,
    instance_segmentation_folder: str,
    output_folder: str,
    *,
    algorithms: Optional[Union[str, List[str]]] = None,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    voxel_sizes: Union[float, List[float]] = -1.0,
    detection_metrics_matching_methods: Union[str, List[str]] = "panoptic_segmentation",
    segmentation_metrics_matching_methods: Union[str, List[str]] = "for_ai_net_coverage",
    compute_partition_metrics: bool = True,
    exclude_unlabeled_false_positives: bool = True,
    min_tree_height_fp: float = 0.0,
    target_invalid_instance_id: int = 0,
    prediction_invalid_instance_id: int = 0,
    uncertain_instance_id: int = -1,
    count_fp_if_matched_with_fn: bool = False,
    failures: Optional[Union[str, List[str]]] = None,
    num_repetitions: int = 1,
    ignore_missing_files: bool = False,
    compute_semantic_segmentation_metrics: bool = False,
    class_to_id: Optional[Dict[str, int]] = None,
    target_class_to_id: Optional[Dict[str, int]] = None,
    aggregate_predicted_classes: Optional[Dict[str, List[str]]] = None,
    instance_segmentation_target_column: str = "instance_id",
    instance_segmentation_prediction_column: str = "instance_id_prediction",
    semantic_segmentation_target_column: str = "classification",
    semantic_segmentation_prediction_columns: Union[str, List[str]] = "classification_prediction",
    semantic_segmentation_suffixes: Optional[List[str]] = None,
    point_cloud_format: str = "laz",
    repeat_downsampling: bool = False,
) -> None:
    """Computes the evaluation metrics for each dataset and algorithm."""

    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)
    datasets_objects = _get_datasets(dataset_folder, datasets=datasets, subset=subset)
    evaluation_voxel_sizes = _get_voxel_sizes(voxel_sizes)

    if isinstance(detection_metrics_matching_methods, str):
        detection_metrics_matching_methods = [detection_metrics_matching_methods]

    if isinstance(segmentation_metrics_matching_methods, str):
        segmentation_metrics_matching_methods = [segmentation_metrics_matching_methods]

    if isinstance(failures, str):
        failures = [failures]

    if isinstance(semantic_segmentation_prediction_columns, str):
        semantic_segmentation_prediction_columns = [semantic_segmentation_prediction_columns]

    if len(semantic_segmentation_prediction_columns) > 1 and semantic_segmentation_suffixes is None:
        raise ValueError(
            "semantic_segmentation_suffixes must be specified when multiple semantic segmentation columns are provided."
        )

    if semantic_segmentation_suffixes is None:
        semantic_segmentation_suffixes = [""]

    if len(semantic_segmentation_suffixes) != len(semantic_segmentation_prediction_columns):
        raise ValueError(
            "Length of semantic_segmentation_suffixes must be the same as for semantic segmentation columns."
        )

    for voxel_size in evaluation_voxel_sizes:  # pylint: disable=too-many-nested-blocks
        if voxel_size > 0:
            resolution_str = f"voxel size {voxel_size} m"
        else:
            resolution_str = "full resolution"
        print("\n" + "-" * 60 + f"\nEvaluation with {resolution_str}\n" + "-" * 60, "\n")
        for algorithm in algorithms:
            algorithm_name = algorithm_names.get(algorithm, algorithm)
            print(f"Evaluate {algorithm}...")

            for dataset_name, dataset in datasets_objects.items():
                print(f"    {dataset_name}")

                for file_id, preprocessed_file_path in dataset.files():
                    for repetition_idx in range(num_repetitions):
                        file_path = (
                            Path(instance_segmentation_folder)
                            / f"{algorithm}-{repetition_idx}"
                            / dataset.__class__.name
                            / file_id
                        ).with_suffix(f".{point_cloud_format}")

                        if num_repetitions == 1 and not file_path.exists():
                            file_path = (
                                Path(instance_segmentation_folder) / algorithm / dataset.__class__.name / file_id
                            ).with_suffix(f".{point_cloud_format}")

                        if not file_path.exists():
                            if failures is not None and (
                                f"{algorithm}:{dataset_name}" in failures
                                or f"{algorithm}:{dataset_name}:{file_id}" in failures
                            ):
                                point_cloud = read(preprocessed_file_path)
                                point_cloud[instance_segmentation_prediction_column] = prediction_invalid_instance_id
                            elif ignore_missing_files:
                                continue
                            else:
                                raise ValueError(f"File {file_path} does not exist.")
                        else:
                            point_cloud = read(file_path)

                        if voxel_size > 0:
                            if repeat_downsampling:
                                _, downsampling_indices, _ = voxel_downsampling(
                                    point_cloud.xyz(), voxel_size, point_aggregation="nearest_neighbor"
                                )
                            else:
                                downsampling_indices_path = (
                                    Path(dataset_folder)
                                    / dataset.__class__.name
                                    / "downsampling"
                                    / f"{file_id}_downsampling_{int(voxel_size * 100)}_cm_indices.npy"
                                )
                                downsampling_indices = np.load(downsampling_indices_path)
                            point_cloud = point_cloud.iloc[downsampling_indices].copy()

                        path_args: Dict[str, Any] = {
                            "dataset": dataset_name,
                            "file_id": file_id,
                            "description": "",
                            "voxel_size": voxel_size,
                            "repetition_idx": repetition_idx,
                        }

                        if compute_semantic_segmentation_metrics:
                            for semantic_segmentation_prediction_column, suffix in zip(
                                semantic_segmentation_prediction_columns, semantic_segmentation_suffixes
                            ):
                                if semantic_segmentation_target_column not in point_cloud.columns:
                                    raise ValueError(
                                        f"Point cloud {file_path} is missing semantic target column "
                                        + f"{semantic_segmentation_target_column!r}."
                                    )
                                if semantic_segmentation_prediction_column not in point_cloud.columns:
                                    raise ValueError(
                                        f"Point cloud {file_path} is missing semantic prediction column "
                                        + f"{semantic_segmentation_prediction_column!r}."
                                    )
                                if class_to_id is None:
                                    raise ValueError(
                                        "Class to ID mapping must be provided for computation of semantic "
                                        + "segmentation metrics."
                                    )

                                semantic_segmentation_target = point_cloud[
                                    semantic_segmentation_target_column
                                ].to_numpy()
                                semantic_segmentation_prediction = point_cloud[
                                    semantic_segmentation_prediction_column
                                ].to_numpy()

                                if target_class_to_id is not None:
                                    remapped_semantic_segmentation_target = semantic_segmentation_target.copy()

                                    for class_name, class_id in target_class_to_id.items():
                                        remapped_semantic_segmentation_target[
                                            semantic_segmentation_target == class_id
                                        ] = class_to_id[class_name]

                                    semantic_segmentation_target = remapped_semantic_segmentation_target

                                if aggregate_predicted_classes is not None:
                                    remapped_semantic_segmentation_prediction = semantic_segmentation_prediction.copy()

                                    for new_class_name, old_class_ids in aggregate_predicted_classes.items():
                                        remapped_semantic_segmentation_prediction[
                                            np.isin(semantic_segmentation_prediction, old_class_ids)
                                        ] = class_to_id[new_class_name]

                                    semantic_segmentation_prediction = remapped_semantic_segmentation_prediction

                                semantic_labeled_mask = np.isin(
                                    semantic_segmentation_target, np.arange(len(class_to_id))
                                )
                                assert semantic_labeled_mask.all()

                                semantic_segmentation_metrics = _compute_semantic_segmentation_metrics(
                                    semantic_segmentation_target,
                                    semantic_segmentation_prediction,
                                    class_to_id,
                                    labeled_mask=semantic_labeled_mask,
                                )

                                algorithm_with_suffix = f"{algorithm}_{suffix}" if suffix != "" else algorithm
                                algorithm_name_with_suffix = (
                                    f"{algorithm_name}_{suffix}" if suffix != "" else algorithm_name
                                )
                                metrics_df = pd.DataFrame([semantic_segmentation_metrics])
                                metrics_df["Algorithm"] = algorithm_name_with_suffix
                                metrics_df["Dataset"] = dataset_name
                                metrics_df["File"] = file_id
                                metrics_df["Repetition"] = repetition_idx
                                ordered_columns = ["Algorithm", "Dataset", "File", "Repetition"]
                                for column in metrics_df.columns:
                                    if column not in ordered_columns:
                                        ordered_columns.append(column)
                                metrics_df = metrics_df[ordered_columns]

                                path_args["metrics_folder"] = Path(output_folder) / "semantic_segmentation"
                                path_args["matching_method"] = None
                                output_file = _get_metrics_file_path(**path_args, algorithm=algorithm_with_suffix)
                                output_file.parent.mkdir(exist_ok=True, parents=True)
                                metrics_df.to_csv(output_file, index=False)

                        target_instance_ids = (
                            point_cloud[instance_segmentation_target_column].to_numpy().astype(np.int64)
                        )
                        consecutive_target_instance_ids = make_labels_consecutive(
                            target_instance_ids, ignore_id=target_invalid_instance_id
                        )
                        if (target_instance_ids != consecutive_target_instance_ids).any():
                            raise ValueError("Target instance IDs must be consecutive.")
                        del consecutive_target_instance_ids

                        predicted_instance_ids = (
                            point_cloud[instance_segmentation_prediction_column].to_numpy().astype(np.int64)
                        )
                        if prediction_invalid_instance_id != target_invalid_instance_id:
                            # shift prediction so that invalid instance IDs are equal
                            predicted_instance_ids = (
                                predicted_instance_ids - prediction_invalid_instance_id + target_invalid_instance_id
                            )

                        consecutive_predicted_instance_ids = make_labels_consecutive(
                            predicted_instance_ids, ignore_id=target_invalid_instance_id
                        )
                        if (predicted_instance_ids != consecutive_predicted_instance_ids).any():
                            raise ValueError("Predicted instance IDs must be consecutive.")
                        del consecutive_predicted_instance_ids

                        labeled_mask = None
                        if exclude_unlabeled_false_positives:
                            if "is_labeled" not in point_cloud:
                                raise ValueError(
                                    "If exclude_unlabeled_false_positives is True, the point clouds must contain a "
                                    + "column 'is_labeled'."
                                )
                            labeled_mask = point_cloud["is_labeled"].to_numpy().astype(bool)

                        for matching_method in detection_metrics_matching_methods:
                            detection_matching_results = match_instances(
                                target_instance_ids,
                                predicted_instance_ids,
                                xyz=point_cloud.xyz(),
                                method=matching_method,  # type: ignore[arg-type]
                                invalid_instance_id=target_invalid_instance_id,
                                uncertain_instance_id=uncertain_instance_id,
                                min_tree_height_fp=min_tree_height_fp,
                                min_precision_fp=0.5,
                                labeled_mask=labeled_mask,
                                return_best_matches=not count_fp_if_matched_with_fn,
                            )
                            matched_target_ids, matched_predicted_ids = detection_matching_results[:2]
                            best_target_ids_per_prediction = None
                            best_predicted_ids_per_target = None
                            if not count_fp_if_matched_with_fn:
                                matching_results_with_best_matches = cast(Tuple[Any, ...], detection_matching_results)
                                best_target_ids_per_prediction = matching_results_with_best_matches[3]
                                best_predicted_ids_per_target = matching_results_with_best_matches[4]

                            detection_metrics = instance_detection_metrics(
                                target_instance_ids,
                                predicted_instance_ids,
                                matched_predicted_ids,
                                matched_target_ids,
                                invalid_instance_id=target_invalid_instance_id,
                                uncertain_instance_id=uncertain_instance_id,
                                count_fp_if_matched_with_fn=count_fp_if_matched_with_fn,
                                best_target_ids_per_prediction=best_target_ids_per_prediction,
                                best_predicted_ids_per_target=best_predicted_ids_per_target,
                            )

                            metrics_df = pd.DataFrame([detection_metrics])
                            metrics_df["Algorithm"] = algorithm_name
                            metrics_df["Dataset"] = dataset_name
                            metrics_df["File"] = file_id
                            metrics_df["Repetition"] = repetition_idx
                            ordered_columns = ["Algorithm", "Dataset", "File", "Repetition"]
                            for column in metrics_df.columns:
                                if column not in ordered_columns:
                                    renamed_column = f"Detection{column}"
                                    metrics_df.rename({column: renamed_column}, axis=1, inplace=True)
                                    ordered_columns.append(renamed_column)
                            metrics_df = metrics_df[ordered_columns]

                            path_args["metrics_folder"] = Path(output_folder) / "instance_detection"
                            path_args["matching_method"] = matching_method
                            output_file = _get_metrics_file_path(**path_args, algorithm=algorithm)
                            output_file.parent.mkdir(exist_ok=True, parents=True)
                            metrics_df.to_csv(output_file, index=False)

                            np.save(
                                _get_metrics_file_path(
                                    **path_args, algorithm=algorithm, prefix="matched_target_ids", suffix="npy"
                                ),
                                matched_target_ids,
                            )
                            np.save(
                                _get_metrics_file_path(
                                    **path_args, algorithm=algorithm, prefix="matched_predicted_ids", suffix="npy"
                                ),
                                matched_predicted_ids,
                            )

                        for matching_method in segmentation_metrics_matching_methods:
                            matched_target_ids, matched_predicted_ids, _ = match_instances(
                                target_instance_ids,
                                predicted_instance_ids,
                                xyz=point_cloud.xyz(),
                                method=matching_method,  # type: ignore[arg-type]
                                invalid_instance_id=target_invalid_instance_id,
                            )

                            path_args["metrics_folder"] = Path(output_folder) / "instance_segmentation"
                            path_args["matching_method"] = matching_method
                            matched_target_ids_file = _get_metrics_file_path(
                                **path_args, algorithm=algorithm, prefix="matched_target_ids", suffix="npy"
                            )
                            matched_target_ids_file.parent.mkdir(exist_ok=True, parents=True)

                            np.save(
                                matched_target_ids_file,
                                matched_target_ids,
                            )
                            np.save(
                                _get_metrics_file_path(
                                    **path_args, algorithm=algorithm, prefix="matched_predicted_ids", suffix="npy"
                                ),
                                matched_predicted_ids,
                            )

                            segmentation_metrics, segmentation_metrics_per_instance = instance_segmentation_metrics(
                                target_instance_ids,
                                predicted_instance_ids,
                                matched_predicted_ids,
                                invalid_instance_id=target_invalid_instance_id,
                            )

                            segmentation_metrics_per_xy_partition = None
                            segmentation_metrics_per_instance_per_xy_partition = None
                            segmentation_metrics_per_z_partition = None
                            segmentation_metrics_per_instance_per_z_partition = None

                            if compute_partition_metrics:
                                (
                                    segmentation_metrics_per_xy_partition,
                                    segmentation_metrics_per_instance_per_xy_partition,
                                ) = instance_segmentation_metrics_per_partition(
                                    point_cloud.xyz(),
                                    target_instance_ids,
                                    predicted_instance_ids,
                                    matched_predicted_ids,
                                    partition="xy",
                                    invalid_instance_id=target_invalid_instance_id,
                                    num_partitions=10,
                                )

                                (
                                    segmentation_metrics_per_z_partition,
                                    segmentation_metrics_per_instance_per_z_partition,
                                ) = instance_segmentation_metrics_per_partition(
                                    point_cloud.xyz(),
                                    target_instance_ids,
                                    predicted_instance_ids,
                                    matched_predicted_ids,
                                    partition="z",
                                    invalid_instance_id=target_invalid_instance_id,
                                    num_partitions=10,
                                )

                            for description, metrics_df in [  # type: ignore[assignment]
                                ("", pd.DataFrame([segmentation_metrics])),
                                ("per_instance", segmentation_metrics_per_instance),
                                ("xy_partition", segmentation_metrics_per_xy_partition),
                                ("xy_partition_per_instance", segmentation_metrics_per_instance_per_xy_partition),
                                ("z_partition", segmentation_metrics_per_z_partition),
                                ("z_partition_per_instance", segmentation_metrics_per_instance_per_z_partition),
                            ]:
                                if "partition" in description and metrics_df is None:
                                    continue
                                metrics_df["Algorithm"] = algorithm_name
                                metrics_df["Dataset"] = dataset_name
                                metrics_df["File"] = file_id
                                metrics_df["Repetition"] = repetition_idx
                                ordered_columns = ["Algorithm", "Dataset", "File", "Repetition"]
                                for column in metrics_df.columns:
                                    if column not in ordered_columns:
                                        renamed_column = f"Segmentation{column}"
                                        metrics_df.rename({column: renamed_column}, axis=1, inplace=True)
                                        ordered_columns.append(renamed_column)
                                metrics_df = metrics_df[ordered_columns]

                                path_args["metrics_folder"] = Path(output_folder) / "instance_segmentation"
                                path_args["matching_method"] = matching_method
                                path_args["description"] = description
                                output_file = _get_metrics_file_path(**path_args, algorithm=algorithm)
                                output_file.parent.mkdir(exist_ok=True, parents=True)
                                metrics_df.to_csv(output_file, index=False)


def export_metrics_for_paper(  # pylint: disable=too-many-locals, too-many-statements
    grouped_metrics_folder: str,
    output_folder: str,
    group_by: str,
    partition: str,
    detection_metrics_matching_method: str,
    segmentation_metrics_matching_method: str,
    *,
    algorithms: Optional[Union[str, List[str]]] = None,
    datasets: Optional[Union[str, List[str]]] = None,
    voxel_size: float = -1.0,
    num_repetitions: int = 1,
    difference_to: Optional[str] = None,
):
    """
    Exports metrics used in the paper as CSV file.
    """

    partition_str = ""
    if partition != "full":
        partition_str = f"_{partition}_partition"

    resolution_str = ""
    if voxel_size > 0:
        resolution_str = f"_{int(voxel_size * 100)}_cm"

    detection_metrics_file_path = (
        Path(grouped_metrics_folder)
        / "instance_detection"
        / detection_metrics_matching_method
        / f"metrics_{group_by}{resolution_str}.csv"
    )
    detection_metrics = pd.read_csv(detection_metrics_file_path)

    seg_metrics_file_path = (
        Path(grouped_metrics_folder)
        / "instance_segmentation"
        / segmentation_metrics_matching_method
        / f"metrics_{group_by}{partition_str}{resolution_str}.csv"
    )
    seg_metrics = pd.read_csv(seg_metrics_file_path)

    metrics = pd.merge(detection_metrics, seg_metrics, on=["Algorithm", "Dataset", "File", "Repetition"], how="inner")

    if datasets is not None:
        if isinstance(datasets, str):
            datasets = [datasets]
        metrics = metrics[metrics["Dataset"].isin(datasets)]

    metric_columns = [col for col in metrics.select_dtypes(include="number").columns if col != "Repetition"]

    aggregation_dict = {}

    for col in metric_columns:
        aggregation_dict[col] = (col, "mean")
        aggregation_dict[f"{col}Std"] = (col, "std")

    metrics = (metrics.groupby(["Algorithm", "Dataset", "File"])[metric_columns]).agg(**aggregation_dict).reset_index()
    metrics.rename(
        {col.title().replace("_", "").replace("Mean", ""): col for col in metric_columns}, axis=1, inplace=True
    )

    metrics_overview = metrics[metrics["File"] == "Total"]

    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)

    baseline_metrics = None
    if difference_to is not None:
        if num_repetitions > 1:
            raise ValueError("difference_to is not supported for runs with multiple repetitions.")
        baseline_metrics = metrics_overview[metrics_overview["Algorithm"] == algorithm_names[difference_to]].copy()
        baseline_metrics = baseline_metrics.dropna(subset=["Dataset"])
        baseline_metrics = baseline_metrics.set_index("Dataset")

    for algorithm in algorithms:
        algorithm_name = algorithm_names.get(algorithm, algorithm)
        dataset_metrics = metrics_overview[metrics_overview["Algorithm"] == algorithm_name].copy()
        dataset_metrics = dataset_metrics.dropna(subset=["Dataset"])
        if len(dataset_metrics) == 0:
            continue

        if baseline_metrics is not None:
            columns_to_diff = [
                "DetectionF1Score",
                "DetectionPrecision",
                "DetectionRecall",
                "SegmentationMeanIoU",
                "SegmentationMeanPrecision",
                "SegmentationMeanRecall",
            ]
            dataset_metrics = dataset_metrics.set_index("Dataset")
            dataset_metrics[columns_to_diff] = dataset_metrics[columns_to_diff] - baseline_metrics[columns_to_diff]
            dataset_metrics = dataset_metrics.reset_index()

        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("ForInstanceV1", r"FOR-instance V1")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("ForInstanceV2", r"FOR-instance V2")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("WythamWoods", r"Wytham Woods")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("WythamWoodsBenchmarking", r"Wytham Woods")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("ForestSemantic", r"ForestSemantic")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("NIBIO_MLS", r"NIBIO MLS")
        dataset_metrics["Dataset"] = dataset_metrics["Dataset"].str.replace("RobsonCreek", r"Robson Creek")
        dataset_metrics.rename({"DetectionF1Score": "DetectionFScore"}, axis=1, inplace=True)

        output_file_path = Path(output_folder) / (
            f"dataset/{algorithm}_{detection_metrics_matching_method}_{segmentation_metrics_matching_method}"
            + f"{resolution_str}.csv"
        )
        output_file_path.parent.mkdir(exist_ok=True, parents=True)
        dataset_metrics.to_csv(output_file_path, sep=";", index=False)


def export_metrics_boxplot(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    dataset_folder: str,
    grouped_metrics_folder: str,
    output_folder: str,
    group_by: str,
    partition: str,
    detection_metrics_matching_method: str,
    segmentation_metrics_matching_method: str,
    *,
    algorithms: Optional[Union[str, List[str]]] = None,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    voxel_size: float = -1.0,
    num_repetitions: int = 1,
    exclude_duplicate_files: bool = True,
):
    """Exports metrics for boxplot visualization."""
    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)
    dataset_objects = _get_datasets(dataset_folder, datasets, subset=subset)
    dataset_names = list(dataset_objects.keys())

    partition_str = ""
    if partition != "full":
        partition_str = f"_{partition}_partition"

    resolution_str = ""
    if voxel_size > 0:
        resolution_str = f"_{int(voxel_size * 100)}_cm"

    detection_metrics_file_path = (
        Path(grouped_metrics_folder)
        / "instance_detection"
        / detection_metrics_matching_method
        / f"metrics_{group_by}{resolution_str}.csv"
    )
    detection_metrics = pd.read_csv(detection_metrics_file_path)

    seg_metrics_file_path = (
        Path(grouped_metrics_folder)
        / "instance_segmentation"
        / segmentation_metrics_matching_method
        / f"metrics_{group_by}{partition_str}{resolution_str}.csv"
    )
    seg_metrics = pd.read_csv(seg_metrics_file_path)

    seg_metrics_per_instance_file_path = (
        Path(grouped_metrics_folder)
        / "instance_segmentation"
        / segmentation_metrics_matching_method
        / f"metrics_{group_by}{partition_str}_per_instance{resolution_str}.csv"
    )
    seg_metrics_per_instance = pd.read_csv(seg_metrics_per_instance_file_path)

    join_columns = ["Algorithm", group_by, "File", "Repetition"]
    if group_by != "Dataset":
        join_columns.append("Dataset")
    metrics = pd.merge(detection_metrics, seg_metrics, on=join_columns, how="inner")
    metrics = metrics[metrics["File"] != "Total"]
    metrics = metrics[metrics["Dataset"].isin(dataset_names)]

    seg_metrics_per_instance = seg_metrics_per_instance[seg_metrics_per_instance["Dataset"].isin(dataset_names)]

    if exclude_duplicate_files:
        metrics = drop_duplicate_files(metrics)
        seg_metrics_per_instance = drop_duplicate_files(seg_metrics_per_instance)

    metric_columns = ["DetectionF1Score", "SegmentationMeanIoU"]
    per_instance_metric_columns = ["SegmentationIoU"]

    grouped_metrics = (
        metrics.groupby(["Algorithm", "Dataset", "File"]).agg(RepetitionCount=("Repetition", "count")).reset_index()
    )

    if (grouped_metrics["RepetitionCount"] != num_repetitions).any():
        raise ValueError("Number of repetitions is inconsistent.")

    if group_by == "TrainingData":
        for group in metrics[group_by].unique():
            for algorithm in algorithms:
                algorithm_name = algorithm_names.get(algorithm, algorithm)
                algorithm_column_name = algorithm.title().replace("_", "")

                algorithm_metrics = metrics[
                    np.logical_and((metrics["Algorithm"] == algorithm_name), (metrics[group_by] == group))
                ].copy()
                algorithm_metrics_per_instance = seg_metrics_per_instance[
                    np.logical_and(
                        (seg_metrics_per_instance["Algorithm"] == algorithm_name),
                        (seg_metrics_per_instance[group_by] == group),
                    )
                ].copy()

                if len(algorithm_metrics) == 0:
                    continue

                output_file_path = Path(output_folder) / (
                    f"boxplot_{inflection.underscore(group_by)}/{algorithm}_"
                    + f"{inflection.underscore(group.replace(' ', '_'))}_{detection_metrics_matching_method}"
                    + f"_{segmentation_metrics_matching_method}{resolution_str}.csv"
                )
                output_file_path.parent.mkdir(exist_ok=True, parents=True)
                algorithm_metrics.to_csv(output_file_path, index=False, sep=";")

                output_file_path = Path(output_folder) / (
                    f"boxplot_{inflection.underscore(group_by)}/{algorithm}_"
                    + f"{inflection.underscore(group.replace(' ', '_'))}_{detection_metrics_matching_method}"
                    + f"_{segmentation_metrics_matching_method}_per_instance{resolution_str}.csv"
                )
                algorithm_metrics_per_instance.to_csv(output_file_path, index=False, sep=";")
        return

    for group in metrics[group_by].unique():
        metrics_per_group = metrics[metrics[group_by] == group]
        seg_metrics_per_instance_per_group = seg_metrics_per_instance[seg_metrics_per_instance[group_by] == group]

        rows = np.unique(metrics_per_group[["Dataset", "File", "Repetition"]].to_numpy().astype(str), axis=0)

        boxplot_metrics = pd.DataFrame(np.arange(len(rows)), columns=["ID"])
        boxplot_metrics[["Dataset", "File", "Repetition"]] = rows

        rows = np.unique(
            seg_metrics_per_instance_per_group[["Dataset", "File", "Repetition", "SegmentationTargetID"]]
            .to_numpy()
            .astype(str),
            axis=0,
        )

        boxplot_metrics_per_instance = pd.DataFrame(np.arange(len(rows)), columns=["ID"])
        boxplot_metrics_per_instance[["Dataset", "File", "Repetition", "SegmentationTargetID"]] = rows

        for algorithm in algorithms:
            algorithm_name = algorithm_names.get(algorithm, algorithm)
            algorithm_column_name = algorithm.title().replace("_", "")

            algorithm_metrics = metrics_per_group[metrics_per_group["Algorithm"] == algorithm_name].copy().reset_index()
            algorithm_metrics_per_instance = (
                seg_metrics_per_instance_per_group[seg_metrics_per_instance_per_group["Algorithm"] == algorithm_name]
                .copy()
                .reset_index()
            )

            if len(algorithm_metrics) == 0:
                continue

            assert len(boxplot_metrics) == len(algorithm_metrics)
            assert len(boxplot_metrics_per_instance) == len(algorithm_metrics_per_instance)

            for metric_column in metric_columns:
                boxplot_metrics[f"{algorithm_column_name}{metric_column}"] = algorithm_metrics[metric_column]
            for metric_column in per_instance_metric_columns:
                boxplot_metrics_per_instance[f"{algorithm_column_name}{metric_column}"] = (
                    algorithm_metrics_per_instance[metric_column]
                )

        output_file_path = Path(output_folder) / (
            f"boxplot_{inflection.underscore(group_by)}/{inflection.underscore(group.replace(' ', '_'))}"
            + f"_{detection_metrics_matching_method}"
            + f"_{segmentation_metrics_matching_method}{resolution_str}.csv"
        )
        output_file_path.parent.mkdir(exist_ok=True, parents=True)
        boxplot_metrics.to_csv(output_file_path, sep=";", index=False)

        output_file_path = Path(output_folder) / (
            f"boxplot_{inflection.underscore(group_by)}/{inflection.underscore(group.replace(' ', '_'))}"
            + f"_{detection_metrics_matching_method}"
            + f"_{segmentation_metrics_matching_method}_per_instance{resolution_str}.csv"
        )
        boxplot_metrics_per_instance.to_csv(output_file_path, sep=";", index=False)


def export_metrics_numerical_predictors(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    dataset_folder: str,
    metrics_per_file_folder: str,
    output_folder: str,
    predictor_variable: str,
    partition: str,
    detection_metrics_matching_method: str,
    segmentation_metrics_matching_method: str,
    *,
    algorithms: Optional[Union[str, List[str]]] = None,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    voxel_size: float = -1.0,
    num_repetitions: int = 1,
    exclude_duplicate_files: bool = True,
    stand_description_file: Optional[str] = None,
    num_groups: int = 3,
):
    """Export metrics fors plotting them against numerical predictor variables."""
    algorithms, _ = _get_algorithms(algorithms=algorithms)

    dataset_objects = _get_datasets(dataset_folder, datasets, subset=subset)

    partition_str = ""
    if partition != "full":
        partition_str = f"_{partition}_partition"

    resolution_str = ""
    if voxel_size > 0:
        resolution_str = f"_{int(voxel_size * 100)}_cm"

    stand_description = None
    if stand_description_file is not None:
        stand_description = pd.read_csv(stand_description_file)

    metric_columns = ["DetectionF1Score", "SegmentationMeanIoU"]
    per_instance_metric_columns = ["SegmentationIoU"]

    aggregated_algorithm_metrics_list = []
    algorithm_metrics_list = []
    algorithm_metrics_per_instance_list = []

    for algorithm in algorithms:  # pylint: disable=too-many-nested-blocks
        print("Export", algorithm)
        metrics_list = []
        metrics_per_instance_list = []
        algorithm_name = algorithm.title().replace("_", "")

        for repetition in range(num_repetitions):
            for dataset_name, dataset in dataset_objects.items():
                for file_id, _ in dataset.files():
                    file_info: Dict[str, Any] = dataset.metadata(file_id)[file_id]  # type: ignore[assignment]

                    file_id_sanitized = file_id.replace("/", "_")

                    detection_metrics_file_path = (
                        Path(metrics_per_file_folder)
                        / "instance_detection"
                        / detection_metrics_matching_method
                        / f"{algorithm}-{repetition}"
                        / f"metrics_{dataset_name}_{file_id_sanitized}{partition_str}{resolution_str}.csv"
                    )
                    detection_metrics = pd.read_csv(detection_metrics_file_path)

                    seg_metrics_file_path = (
                        Path(metrics_per_file_folder)
                        / "instance_segmentation"
                        / segmentation_metrics_matching_method
                        / f"{algorithm}-{repetition}"
                        / f"metrics_{dataset_name}_{file_id_sanitized}{partition_str}{resolution_str}.csv"
                    )
                    seg_metrics = pd.read_csv(seg_metrics_file_path)

                    seg_metrics_per_instance_file_path = (
                        Path(metrics_per_file_folder)
                        / "instance_segmentation"
                        / segmentation_metrics_matching_method
                        / f"{algorithm}-{repetition}"
                        / f"metrics_{dataset_name}_{file_id_sanitized}{partition_str}_per_instance{resolution_str}.csv"
                    )
                    seg_metrics_per_instance = pd.read_csv(seg_metrics_per_instance_file_path)

                    join_columns = ["Algorithm", "Dataset", "File", "Repetition"]
                    file_metrics = pd.merge(detection_metrics, seg_metrics, on=join_columns, how="inner")

                    if stand_description is not None:
                        file_info_df = stand_description[
                            np.logical_and(
                                (stand_description["Dataset"] == dataset_name), (stand_description["File"] == file_id)
                            )
                        ]
                        # files included in both FOR-instance V1 and FOR-instance V2 only appear once in the stand
                        # description
                        if len(file_info_df) == 0 and dataset_name == "ForInstanceV2":
                            v1_file_id = file_id.split("/", maxsplit=1)[1].split("_", maxsplit=1)[1]
                            v1_file_id = "/".join(v1_file_id.split("_", maxsplit=1)).removesuffix("_test")
                            file_info_df = stand_description[
                                np.logical_and(
                                    (stand_description["Dataset"] == "ForInstanceV1"),
                                    (stand_description["File"] == v1_file_id),
                                )
                            ]
                        if len(file_info_df) == 0 and dataset_name == "NIBIO_MLS" and ("burum" in file_id):
                            file_info_df = stand_description[
                                np.logical_and(
                                    (stand_description["Dataset"] == "ForInstanceV2"),
                                    (stand_description["File"] == "test_data/NIBIO_MLS_MLS_burumPlot_2_panoptic_test"),
                                )
                            ]

                        assert len(file_info_df) == 1, len(file_info_df)
                        variable_value = file_info_df.iloc[0][predictor_variable]
                    else:
                        variable_value = file_info[predictor_variable]

                    file_metrics[predictor_variable] = variable_value
                    seg_metrics_per_instance[predictor_variable] = variable_value

                    metrics_list.append(file_metrics)
                    metrics_per_instance_list.append(seg_metrics_per_instance)

        algorithm_metrics = pd.concat(metrics_list)
        algorithm_metrics_per_instance = pd.concat(metrics_per_instance_list)

        agg_dict = {}
        for column in metric_columns:
            agg_dict[f"{column}Mean"] = (column, "mean")
            agg_dict[f"{column}Std"] = (column, "std")
        agg_dict["RepetitionCount"] = ("Repetition", "count")

        agg_algorithm_metrics = (
            algorithm_metrics.groupby(["Algorithm", "Dataset", "File", predictor_variable])
            .agg(**agg_dict)
            .reset_index()
        )

        if (agg_algorithm_metrics["RepetitionCount"] != num_repetitions).any():
            raise ValueError("Number of repetitions is inconsistent.")

        agg_dict.pop("RepetitionCount")

        algorithm_metrics = algorithm_metrics[
            ["Dataset", "File", "Repetition", predictor_variable, *metric_columns]
        ].copy()
        algorithm_metrics.rename(
            {column: f"{algorithm_name}{column}" for column in metric_columns}, axis=1, inplace=True
        )
        aggregated_algorithm_metrics_list.append(agg_algorithm_metrics)

        agg_algorithm_metrics = agg_algorithm_metrics[["Dataset", "File", predictor_variable, *agg_dict.keys()]].copy()
        agg_algorithm_metrics.rename({column: f"{algorithm_name}{column}" for column in agg_dict}, axis=1, inplace=True)
        algorithm_metrics_list.append(algorithm_metrics)

        algorithm_metrics_per_instance = algorithm_metrics_per_instance[
            ["Dataset", "File", "Repetition", "SegmentationTargetID", predictor_variable, *per_instance_metric_columns]
        ].copy()
        algorithm_metrics_per_instance.rename(
            {column: f"{algorithm_name}{column}" for column in per_instance_metric_columns}, axis=1, inplace=True
        )
        algorithm_metrics_per_instance_list.append(algorithm_metrics_per_instance)

    filtered_metrics = [algorithm_metrics_list[0]]
    for metric in algorithm_metrics_list[1:]:
        metric.drop(["Dataset", "File", "Repetition", predictor_variable], axis=1, inplace=True)
        filtered_metrics.append(metric)
    metrics = pd.concat(filtered_metrics, axis=1)

    filtered_metrics = [aggregated_algorithm_metrics_list[0]]
    for metric in aggregated_algorithm_metrics_list[1:]:
        metric.drop(["Dataset", "File", predictor_variable], axis=1, inplace=True)
        filtered_metrics.append(metric)
    agg_metrics = pd.concat(filtered_metrics, axis=1)

    filtered_metrics = [algorithm_metrics_per_instance_list[0]]
    for metric in algorithm_metrics_per_instance_list[1:]:
        metric.drop(["Dataset", "File", "Repetition", "SegmentationTargetID", predictor_variable], axis=1, inplace=True)
        filtered_metrics.append(metric)
    metrics_per_instance = pd.concat(filtered_metrics, axis=1)

    if exclude_duplicate_files:
        metrics = drop_duplicate_files(metrics)
        agg_metrics = drop_duplicate_files(agg_metrics)
        metrics_per_instance = drop_duplicate_files(metrics_per_instance)

    metrics.sort_values(by=predictor_variable, inplace=True)
    agg_metrics.sort_values(by=predictor_variable, inplace=True)
    metrics_per_instance.sort_values(by=predictor_variable, inplace=True)

    # export aggregated metrics in a single file for line chart visualization
    output_file_path = (
        Path(output_folder)
        / "linecharts_numerical_predictors"
        / (
            f"linechart_{inflection.underscore(predictor_variable)}_{detection_metrics_matching_method}"
            + f"_{segmentation_metrics_matching_method}{resolution_str}.csv"
        )
    )
    output_file_path.parent.mkdir(exist_ok=True, parents=True)
    agg_metrics.to_csv(output_file_path, sep=";", index=False)

    # group metrics for boxplot visualization
    predictor = metrics[predictor_variable].to_numpy()

    group_boundaries = np.quantile(predictor, np.linspace(0, 1, num_groups + 1))
    group_boundaries[-1] = np.inf

    print("Group boundaries:", group_boundaries)

    for description, metrics_df in (("", metrics), ("_per_instance", metrics_per_instance)):

        for group_idx in range(num_groups):
            group_mask = np.logical_and(
                metrics_df[predictor_variable] >= group_boundaries[group_idx],
                metrics_df[predictor_variable] < group_boundaries[group_idx + 1],
            )

            output_file_path = (
                Path(output_folder)
                / f"boxplot_{inflection.underscore(predictor_variable)}"
                / (
                    f"group_{group_idx}_{detection_metrics_matching_method}"
                    + f"_{segmentation_metrics_matching_method}{description}{resolution_str}.csv"
                )
            )
            output_file_path.parent.mkdir(exist_ok=True, parents=True)
            metrics_df[group_mask].to_csv(output_file_path, sep=";", index=False)


def export_computational_metrics(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    dataset_folder: str,
    instance_segmentation_folder: str,
    output_folder: str,
    algorithms: Optional[Union[str, List[str]]],
    *,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    difference_to: Optional[str] = None,
    num_repetitions: int = 1,
    example_files: Optional[List[Tuple[str, str]]] = None,
    time_unit: Literal["s", "min", "h"] = "s",
) -> None:
    """
    Export metrics regarding the computational efficiency of the algorithms as a CSV file.
    """

    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)
    dataset_objects = _get_datasets(dataset_folder, datasets=datasets, subset=subset)

    if example_files is None:

        example_files = []

        if datasets is None or "ForInstanceV1" in datasets:
            example_files.append(("FOR-instance V1, RMIT, test", "ForInstanceV1/RMIT/test_metrics.csv"))
        if datasets is None or "ForInstanceV2" in datasets:
            example_files.append(
                ("FOR-instance V2, BlueCat, test", "ForInstanceV2/test_data/BlueCat_RN_merged_trees_test_metrics.csv")
            )
        if datasets is None or "Forest3D" in datasets:
            example_files.append(("Forest3D", "Forest3D/forest_3d_metrics.csv"))
        if datasets is None or "ForestSemantic" in datasets:
            example_files.append(("ForestSemantic, plot 1", "ForestSemantic/Plot_1_metrics.csv"))
        if datasets is None or "LAUTx" in datasets:
            example_files.append(("LAUTx, plot 1", "LAUTx/p1_metrics.csv"))
        if datasets is None or "Litchfield" in datasets:
            example_files.append(("Litchfield, test", "Litchfield/litchfield_test_metrics.csv"))
        if datasets is None or "NIBIO_MLS" in datasets:
            example_files.append(("NBIO MLS, test, plot 56", "NIBIO_MLS/test/plot56_tile_-25_-25_metrics.csv"))
        if datasets is None or "Ofental" in datasets:
            example_files.append(("Ofental, test", "Ofental/ofental_test_metrics.csv"))
        if datasets is None or "RobsonCreek" in datasets:
            example_files.append(("Robson Creek, test", "RobsonCreek/robsoncreek_test_metrics.csv"))
        if datasets is None or "Litchfield" in datasets:
            example_files.append(("Litchfield, test", "Litchfield/litchfield_test_metrics.csv"))
        if datasets is None or "TreeLearn" in datasets:
            example_files.append(("TreeLearn, L1W", "TreeLearn/L1W_metrics.csv"))
        if datasets is None or "WythamWoodsBenchmarking" in datasets:
            example_files.append(("Wytham Woods, test", "WythamWoods/wytham_test_metrics.csv"))
        if datasets is None or "WythamWoodsTreeLearn" in datasets:
            example_files.append(("Wytham Woods", "WythamWoods/wytham_metrics.csv"))

    Path(output_folder).mkdir(parents=True, exist_ok=True)

    time_factor = 1
    if time_unit == "min":
        time_factor = 60
    if time_unit == "h":
        time_factor = 60**2

    print("Export computational metrics for example files...")
    for algorithm in algorithms:
        print(f"Evaluate {algorithm}...")
        algorithm_name = algorithm_names.get(algorithm, algorithm)
        example_computational_metrics = []
        for file_name, file_path in example_files:
            best_metrics: Dict[str, Any] = {
                "WallClockTime": np.inf,
                "CPUTime": np.inf,
                "MaxResidentSetSize": np.inf,
            }
            best_baseline_metrics: Dict[str, Any] = {
                "WallClockTime": np.inf,
                "CPUTime": np.inf,
                "MaxResidentSetSize": np.inf,
            }
            for repetition in range(num_repetitions):
                metrics_file_path = Path(instance_segmentation_folder) / f"{algorithm}-{repetition}" / file_path

                if num_repetitions == 1 and not metrics_file_path.exists():
                    metrics_file_path = Path(instance_segmentation_folder) / algorithm / file_path

                if not metrics_file_path.exists():
                    continue

                metrics_df = pd.read_csv(metrics_file_path)

                assert len(metrics_df) == 1

                metrics = metrics_df.iloc[0]

                if metrics["Wall Clock Time [s]"] < best_metrics["WallClockTime"]:
                    best_metrics["WallClockTime"] = metrics["Wall Clock Time [s]"]
                if metrics["CPU Time [s]"] < best_metrics["CPUTime"]:
                    best_metrics["CPUTime"] = metrics["CPU Time [s]"]
                if metrics["Maximum Resident Set Size [MB]"] < best_metrics["MaxResidentSetSize"]:
                    best_metrics["MaxResidentSetSize"] = metrics["Maximum Resident Set Size [MB]"]

            if difference_to is not None:
                baseline_metrics_path = Path(instance_segmentation_folder) / f"{difference_to}-{repetition}" / file_path

                if num_repetitions == 1 and not baseline_metrics_path.exists():
                    baseline_metrics_path = Path(instance_segmentation_folder) / difference_to / file_path

                baseline_metrics_df = pd.read_csv(baseline_metrics_path)

                assert len(baseline_metrics_df) == 1

                baseline_metrics = baseline_metrics_df.iloc[0]

                if baseline_metrics["Wall Clock Time [s]"] < best_baseline_metrics["WallClockTime"]:
                    best_baseline_metrics["WallClockTime"] = baseline_metrics["Wall Clock Time [s]"]
                if baseline_metrics["CPU Time [s]"] < best_baseline_metrics["CPUTime"]:
                    best_baseline_metrics["CPUTime"] = baseline_metrics["CPU Time [s]"]
                if baseline_metrics["Maximum Resident Set Size [MB]"] < best_baseline_metrics["MaxResidentSetSize"]:
                    best_baseline_metrics["MaxResidentSetSize"] = baseline_metrics["Maximum Resident Set Size [MB]"]

                for key, value in metrics.items():
                    best_metrics[key] = value - baseline_metrics[key]  # type: ignore[index, call-overload]

            best_metrics["Algorithm"] = algorithm_name
            best_metrics["FileCamelCase"] = inflection.camelize(
                file_name.replace(", ", "_").replace(" ", "_").replace("-", "_")
            )
            best_metrics["File"] = file_name
            best_metrics["WallClockTime"] = best_metrics["WallClockTime"] / time_factor
            best_metrics["CPUTime"] = best_metrics["CPUTime"] / time_factor
            best_metrics["MaxResidentSetSize"] = best_metrics["MaxResidentSetSize"] / 1000
            for column in ["WallClockTime", "CPUTime", "MaxResidentSetSize"]:
                best_metrics[column] = np.round(best_metrics[column], 2)
            example_computational_metrics.append(best_metrics)

        if len(example_computational_metrics) > 0:
            computational_metrics_df = pd.DataFrame(example_computational_metrics)
            output_file_path = Path(output_folder) / f"{algorithm}_example_files.csv"
            computational_metrics_df.to_csv(output_file_path, index=False, sep=";")

    print("Export computational metrics for entire datasets...")
    for algorithm in algorithms:  # pylint: disable=too-many-nested-blocks
        print(f"Evaluate {algorithm}...")
        algorithm_name = algorithm_names.get(algorithm, algorithm)
        computational_metrics = []

        for dataset in dataset_objects.values():
            dataset_name = dataset.__class__.name
            metrics_per_dataset = []
            for file_id, _ in dataset.files():
                best_metrics = {
                    "WallClockTime": np.inf,
                    "CPUTime": np.inf,
                    "MaxResidentSetSize": np.inf,
                }
                best_baseline_metrics = {
                    "WallClockTime": np.inf,
                    "CPUTime": np.inf,
                    "MaxResidentSetSize": np.inf,
                }

                for repetition in range(num_repetitions):
                    metrics_file_path = (
                        Path(instance_segmentation_folder)
                        / f"{algorithm}-{repetition}"
                        / dataset_name
                        / f"{file_id}_metrics.csv"
                    )

                    if num_repetitions == 1 and not metrics_file_path.exists():
                        metrics_file_path = (
                            Path(instance_segmentation_folder) / algorithm / dataset_name / f"{file_id}_metrics.csv"
                        )
                    metrics_df = pd.read_csv(metrics_file_path)

                    assert len(metrics_df) == 1

                    metrics = metrics_df.iloc[0]

                    if metrics["Wall Clock Time [s]"] < best_metrics["WallClockTime"]:
                        best_metrics["WallClockTime"] = metrics["Wall Clock Time [s]"]
                    if metrics["CPU Time [s]"] < best_metrics["CPUTime"]:
                        best_metrics["CPUTime"] = metrics["CPU Time [s]"]
                    if metrics["Maximum Resident Set Size [MB]"] < best_metrics["MaxResidentSetSize"]:
                        best_metrics["MaxResidentSetSize"] = metrics["Maximum Resident Set Size [MB]"]

                    if difference_to is not None:
                        baseline_metrics_path = (
                            Path(instance_segmentation_folder) / difference_to / dataset_name / f"{file_id}_metrics.csv"
                        )
                        baseline_metrics_df = pd.read_csv(baseline_metrics_path)

                        assert len(baseline_metrics_df) == 1

                        baseline_metrics = baseline_metrics_df.iloc[0]

                        if baseline_metrics["Wall Clock Time [s]"] < best_baseline_metrics["WallClockTime"]:
                            best_baseline_metrics["WallClockTime"] = baseline_metrics["Wall Clock Time [s]"]
                        if baseline_metrics["CPU Time [s]"] < best_baseline_metrics["CPUTime"]:
                            best_baseline_metrics["CPUTime"] = baseline_metrics["CPU Time [s]"]
                        if (
                            baseline_metrics["Maximum Resident Set Size [MB]"]
                            < best_baseline_metrics["MaxResidentSetSize"]
                        ):
                            best_baseline_metrics["MaxResidentSetSize"] = baseline_metrics[
                                "Maximum Resident Set Size [MB]"
                            ]

                        for key, value in metrics.items():
                            best_metrics[key] = value - baseline_metrics[key]  # type: ignore[index, call-overload]

                best_metrics["Algorithm"] = algorithm_name
                best_metrics["File"] = file_id
                best_metrics["WallClockTime"] = best_metrics["WallClockTime"] / time_factor
                best_metrics["CPUTime"] = best_metrics["CPUTime"] / time_factor
                best_metrics["MaxResidentSetSize"] = best_metrics["MaxResidentSetSize"] / 1000
                for column in ["WallClockTime", "CPUTime", "MaxResidentSetSize"]:
                    best_metrics[column] = np.round(best_metrics[column], 2)
                metrics_per_dataset.append(best_metrics)
            metrics_per_dataset_df = pd.DataFrame(metrics_per_dataset)
            total_metrics = {
                "Dataset": dataset_name,
                "DatasetCamelCase": inflection.camelize(
                    dataset_name.replace(" ", "_").replace(" ", "_").replace(",", "_")
                ),
                "Algorithm": algorithm,
                "WallClockTime": metrics_per_dataset_df["WallClockTime"].sum(),
                "CPUTime": metrics_per_dataset_df["CPUTime"].sum(),
                "MaxResidentSetSize": metrics_per_dataset_df["MaxResidentSetSize"].max(),
            }
            computational_metrics.append(total_metrics)

        if len(computational_metrics) > 0:
            computational_metrics_df = pd.DataFrame(computational_metrics)
            output_file_path = Path(output_folder) / f"{algorithm}_datasets.csv"
            computational_metrics_df.to_csv(output_file_path, index=False, sep=";")


def export_computational_metrics_boxplot(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    dataset_folder: str,
    instance_segmentation_folder: str,
    output_folder: str,
    algorithms: Optional[Union[str, List[str]]],
    *,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    num_repetitions: int = 1,
) -> None:
    """
    Export computational metrics for boxplot visualization.
    """
    algorithms, _ = _get_algorithms(algorithms=algorithms)
    dataset_objects = _get_datasets(dataset_folder, datasets=datasets, subset=subset)

    print("Export computational metrics for entire datasets...")

    for dataset in dataset_objects.values():
        dataset_name = cast(str, dataset.__class__.name)
        print(f"Evaluate {dataset_name}...")

        metrics_per_dataset = []
        for file_id, _ in dataset.files():
            metrics_per_file = {}
            for algorithm in algorithms:
                algorithm_column_name = algorithm.title().replace(" ", "").replace("_", "")

                metrics_per_repetition = []

                for repetition_idx in range(num_repetitions):
                    metrics_file_path = (
                        Path(instance_segmentation_folder)
                        / f"{algorithm}-{repetition_idx}"
                        / dataset_name
                        / f"{file_id}_metrics.csv"
                    )
                    if num_repetitions == 1 and not metrics_file_path.exists():
                        metrics_file_path = (
                            Path(instance_segmentation_folder) / algorithm / dataset_name / f"{file_id}_metrics.csv"
                        )

                    metrics_per_repetition.append(pd.read_csv(metrics_file_path))

                metrics = pd.concat(metrics_per_repetition)

                metrics_per_file["File"] = file_id
                metrics_per_file[f"{algorithm_column_name}WallclockTime"] = metrics["Wall Clock Time [s]"].min()
                metrics_per_file[f"{algorithm_column_name}CPUTime"] = metrics["CPU Time [s]"].min()
                metrics_per_file[f"{algorithm_column_name}MaxResidentSetSize"] = metrics[
                    "Maximum Resident Set Size [MB]"
                ].min()
                metrics_per_dataset.append(metrics_per_file)

        if len(metrics_per_dataset) > 0:
            metrics_per_dataset_df = pd.DataFrame(metrics_per_dataset)
            output_file_path = Path(output_folder) / f"{dataset_name}.csv"
            output_file_path.parent.mkdir(exist_ok=True, parents=True)
            metrics_per_dataset_df.to_csv(output_file_path, index=False, sep=";")


def export_detailed_computational_metrics_tree_x(  # pylint: disable=too-many-locals,too-many-branches,too-many-statements
    instance_segmentation_folder: str,
    output_folder: str,
    algorithm_for_instance: str,
    algorithm_other: str,
    datasets: Optional[Union[str, List[str]]] = None,
):
    """
    Exports detailed metrics regarding the computational efficiency of the individual steps of the treeX algorithm.
    """

    example_files = []
    if datasets is None or "ForInstanceV1" in datasets:
        example_files.append(
            (r"FOR-instance V1, RMIT, test", "ForInstanceV1/RMIT/test_detailed_performance_metrics.csv")
        )
    if datasets is None or "ForInstanceV2" in datasets:
        example_files.append(
            (r"FOR-instance V2, RMIT, test", "ForInstanceV2/RMIT/test_detailed_performance_metrics.csv")
        )
    if datasets is None or "Forest3D" in datasets:
        example_files.append((r"Forest3D, test", "Forest3D/forest3d_test_detailed_performance_metrics.csv"))
    if datasets is None or "ForestSemantic" in datasets:
        example_files.append((r"ForestSemantic, plot 1", "ForestSemantic/Plot_1_detailed_performance_metrics.csv"))
    if datasets is None or "LAUTx" in datasets:
        example_files.append(("LAUTx, plot 1", "LAUTx/p1_detailed_performance_metrics.csv"))
    if datasets is None or "Litchfield" in datasets:
        example_files.append(("Litchfield, test", "Litchfield/litchfield_test_detailed_performance_metrics.csv"))
    if datasets is None or "NIBIO_MLS" in datasets:
        example_files.append(
            (r"NBIO MLS, test, plot 56", "NIBIO_MLS/test/plot56_tile_-25_-25_detailed_performance_metrics.csv")
        )
    if datasets is None or "Ofental" in datasets:
        example_files.append(("Ofental, test", "Ofental/ofental_test_detailed_performance_metrics.csv"))
    if datasets is None or "RobsonCreek" in datasets:
        example_files.append(("Robson Creek, test", "RobsonCreek/robsoncreek_test_detailed_performance_metrics.csv"))
    if datasets is None or "TreeLearn" in datasets:
        example_files.append(("TreeLearn, L1W", "TreeLearn/L1W_detailed_performance_metrics.csv"))
    if datasets is None or "WythamWoodsBenchmarking" in datasets:
        example_files.append((r"Wytham Woods", "WythamWoods/wytham_test_detailed_performance_metrics.csv"))
    if datasets is None or "WythamWoodsTreeLearn" in datasets:
        example_files.append((r"Wytham Woods", "WythamWoods/wytham_detailed_performance_metrics.csv"))

    for metric_name, metric in [
        ("wallclock_time", "Wallclock Time [s]"),
        ("cpu_time", "CPU Time [s]"),
        ("max_rss", "Memory Usage [GB]"),
    ]:
        computational_metrics = []

        for file_name, file_path in example_files:
            if r"FOR\-instance" in file_name:
                metrics_file_path = Path(instance_segmentation_folder) / algorithm_for_instance / file_path
            else:
                metrics_file_path = Path(instance_segmentation_folder) / algorithm_other / file_path

            if not metrics_file_path.exists():
                print("skip", metrics_file_path)
                continue

            metrics = pd.read_csv(metrics_file_path)
            if metric in ["Wallclock Time [s]", "CPU Time [s]"]:
                metrics["TimeMin"] = np.round(metrics[metric] / 60, 2)
                metrics = metrics[["Description", "TimeMin"]]
            else:
                metrics = metrics[["Description", metric]]

            metrics = metrics.transpose()
            metrics.columns = metrics.iloc[0]
            metrics = metrics.drop(metrics.index[0])
            metrics["File"] = file_name
            computational_metrics.append(metrics)

            if (r"FOR-instance" in file_name) and "Time" in metric:
                # the TLS preset stops before region grodwing for the FOR-instance dataset
                column = "Segmentation of entire trees (region growing)"
                if column not in metrics:
                    metrics[column] = 0
            if r"TreeLearn" in file_name or r"Wytham Woods" in file_name and "Time" in metric:
                # these point clouds don't include intensity values
                column = "Filtering of stem clusters based on intensity values"
                if column not in metrics:
                    metrics[column] = 0

        output_path = Path(output_folder) / f"detailed_{metric_name}.csv"
        metrics_df = pd.concat(computational_metrics)
        metrics_df.rename(
            {
                "Terrain classification": "TerrainClassification",
                "DTM rasterization": "DTMRasterization",
                "Construction of digital terrain model": "DTMConstruction",
                "Computation of point heights above terrain": "DistToDTMComputation",
                "2D DBSCAN": "2dDBSCAN",
                "Filtering of stem clusters based on point count": "FilteringPointCount",
                "Filtering of stem clusters based on vertical extent": "FilteringVerticalExtent",
                "3D DBSCAN": "3dDBSCAN",
                "Filtering of stem clusters based on intensity values": "FilteringIntensity",
                "Filtering of stem clusters based on PCA": "FilteringPCA",
                "Fitting of circles / ellipses to stem candidates": "CircleEllipseFitting",
                "Filtering of stem clusters based on standard deviation of circle /"
                + " ellipse diameters": "FilteringCircleStd",
                "Computation of stem positions": "ComputationStemPositions",
                "Computation of stem diameters": "ComputationStemDiameters",
                "Detection of tree stems": "StemDetection",
                "Segmentation of entire trees (region growing)": "RegionGrowing",
            },
            axis=1,
            inplace=True,
        )
        metrics_df.to_csv("performance_metircs.csv", index=False, sep=";")

        metrics_df["DTMConstruction"] = metrics_df["DTMConstruction"] + metrics_df["DistToDTMComputation"]
        metrics_df["StemFiltering"] = (
            metrics_df["FilteringPointCount"]
            + metrics_df["FilteringVerticalExtent"]
            + metrics_df["FilteringIntensity"]
            + metrics_df["FilteringPCA"]
            + metrics_df["FilteringCircleStd"]
        )
        metrics_df["StemDetectionOther"] = metrics_df["StemDetection"] - (
            metrics_df["2dDBSCAN"]
            + metrics_df["3dDBSCAN"]
            + metrics_df["StemFiltering"]
            + metrics_df["CircleEllipseFitting"]
            + metrics_df["ComputationStemPositions"]
            + metrics_df["ComputationStemDiameters"]
        )
        metrics_df.drop(
            [
                "TerrainClassification",
                "DTMRasterization",
                "DistToDTMComputation",
                "FilteringPointCount",
                "FilteringVerticalExtent",
                "FilteringIntensity",
                "FilteringPCA",
                "FilteringCircleStd",
            ],
            axis=1,
            inplace=True,
        )

        ordered_columns = ["File"]
        for column in metrics_df.columns:
            if column not in ordered_columns:
                ordered_columns.append(column)
        metrics_df = metrics_df[ordered_columns]

        metrics_df.to_csv(output_path, index=False, sep=";")


def export_point_cloud_detection_results(  # pylint: disable=too-many-locals, too-many-branches, too-many-statements
    dataset_folder: str,
    instance_segmentation_folder: str,
    per_file_metrics_folder: str,
    output_folder: str,
    algorithms: Optional[Union[str, List[str]]],
    *,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    voxel_sizes: Union[float, List[float]] = -1,
    detection_metrics_matching_method: str = "panoptic_segmentation",
    invalid_instance_id: int = 0,
    min_precision_fp: float = 0.5,
    repetition_idx: int = 0,
):
    """
    Exports the processed point clouds with columns :code:`tp_instance`, code:`fp_instance`, and :code:`fn_instance`,
    indicating which instances are true positive, false positive, and false negative detections, respectively.
    Additionally, the columns :code:`tp_point`, :code:`fp_point`, and :code:`fn_point` are added that represent true
    positiv., false positive, and false negative points with regard to the point-wise segmentation.
    """

    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)
    dataset_objects = _get_datasets(dataset_folder, datasets=datasets, subset=subset)
    evaluation_voxel_sizes = _get_voxel_sizes(voxel_sizes=voxel_sizes)

    for algorithm in algorithms:  # pylint: disable=too-many-nested-blocks
        algorithm_name = algorithm_names.get(algorithm, algorithm)
        print("\n" + "-" * 60 + f"\nExport results of {algorithm_name}\n" + "-" * 60, "\n")
        algorithm_folder = Path(instance_segmentation_folder) / algorithm
        for voxel_size in evaluation_voxel_sizes:
            if voxel_size > 0:
                resolution_str = f"_{int(voxel_size * 100)}_cm"
            else:
                resolution_str = ""

            for dataset_name, dataset in dataset_objects.items():
                print(dataset_name)
                dataset_folder_path = Path(algorithm_folder) / dataset.__class__.name
                for file_id, _ in dataset.files():
                    print(f"  {file_id}")

                    matched_target_ids_file = _get_metrics_file_path(
                        Path(per_file_metrics_folder) / "instance_detection",
                        detection_metrics_matching_method,
                        file_id,
                        "",
                        voxel_size,
                        prefix="matched_target_ids",
                        suffix="npy",
                        algorithm=algorithm,
                        dataset=dataset_name,
                        repetition_idx=repetition_idx,
                    )
                    matched_predicted_ids_file = _get_metrics_file_path(
                        Path(per_file_metrics_folder) / "instance_detection",
                        detection_metrics_matching_method,
                        file_id,
                        "",
                        voxel_size,
                        prefix="matched_predicted_ids",
                        suffix="npy",
                        algorithm=algorithm,
                        dataset=dataset_name,
                        repetition_idx=repetition_idx,
                    )

                    matched_target_ids = np.load(matched_target_ids_file)
                    matched_predicted_ids = np.load(matched_predicted_ids_file)

                    point_cloud = read((dataset_folder_path / file_id).with_suffix(".laz"))
                    labeled_mask = point_cloud["is_labeled"].to_numpy()

                    target_instance_ids = point_cloud["instance_id"].to_numpy()
                    consecutive_target_instance_ids = make_labels_consecutive(
                        target_instance_ids, ignore_id=invalid_instance_id
                    )
                    if (target_instance_ids != consecutive_target_instance_ids).any():
                        raise ValueError("Target instance IDs must be consecutive.")
                    del consecutive_target_instance_ids

                    prediction_instance_ids = point_cloud["instance_id_prediction"].to_numpy()
                    consecutive_prediction_instance_ids = make_labels_consecutive(
                        prediction_instance_ids, ignore_id=invalid_instance_id
                    )
                    if (prediction_instance_ids != consecutive_prediction_instance_ids).any():
                        raise ValueError("Predicted instance IDs must be consecutive.")
                    del consecutive_prediction_instance_ids

                    unique_target_instance_ids = np.unique(target_instance_ids)
                    unique_target_instance_ids = unique_target_instance_ids[
                        unique_target_instance_ids != invalid_instance_id
                    ]
                    unique_prediction_instance_ids = np.unique(prediction_instance_ids)
                    unique_prediction_instance_ids = unique_prediction_instance_ids[
                        unique_prediction_instance_ids != invalid_instance_id
                    ]

                    if len(unique_target_instance_ids) > 0:
                        start_instance_id_target = unique_target_instance_ids.min()
                    else:
                        start_instance_id_target = None
                    if len(unique_prediction_instance_ids) > 0:
                        start_instance_id_prediction = unique_prediction_instance_ids.min()
                    else:
                        start_instance_id_prediction = None

                    if (
                        start_instance_id_target is not None
                        and start_instance_id_prediction is not None
                        and start_instance_id_target != start_instance_id_prediction
                    ):
                        raise ValueError("Start instance IDs for target and prediction must be identical.")

                    point_cloud["tp_instance"] = 0
                    point_cloud["fp_instance"] = 0
                    point_cloud["fn_instance"] = 0

                    for target_idx, target_id in enumerate(unique_target_instance_ids):
                        instance_mask = target_instance_ids == target_id

                        if matched_predicted_ids[target_idx] == invalid_instance_id:
                            point_cloud.loc[instance_mask, "fn_instance"] = 1
                        else:
                            point_cloud.loc[instance_mask, "tp_instance"] = 1

                    for prediction_idx, predicted_id in enumerate(unique_prediction_instance_ids):
                        instance_mask = prediction_instance_ids == predicted_id

                        if matched_target_ids[prediction_idx] == invalid_instance_id:
                            intersection = np.logical_and(labeled_mask, instance_mask).sum()
                            precision = intersection / instance_mask.sum()

                            if precision >= min_precision_fp:
                                point_cloud.loc[instance_mask, "fp_instance"] = 1

                    point_cloud["tp_point"] = 0
                    point_cloud["fp_point"] = 0
                    point_cloud["fn_point"] = 0

                    for target_idx, target_id in enumerate(unique_target_instance_ids):
                        target_mask = target_instance_ids == target_id
                        predicted_id = matched_predicted_ids[target_idx]

                        if predicted_id == invalid_instance_id:
                            point_cloud.loc[target_mask, "fn_point"] = 1
                            continue

                        prediction_mask = prediction_instance_ids == predicted_id

                        tp_mask = np.logical_and(target_mask, prediction_mask)
                        fn_mask = np.logical_and(target_mask, np.logical_not(prediction_mask))

                        point_cloud.loc[tp_mask, "tp_point"] = 1
                        point_cloud.loc[fn_mask, "fn_point"] = 1
                    for prediction_idx, prediction_id in enumerate(unique_prediction_instance_ids):
                        prediction_mask = np.logical_and(prediction_instance_ids == prediction_id, labeled_mask)
                        target_id = matched_target_ids[prediction_idx]

                        if target_id == invalid_instance_id:
                            point_cloud.loc[prediction_mask, "fp_point"] = 1
                            continue

                        fp_mask = np.logical_and(prediction_mask, target_instance_ids != target_id)

                        point_cloud.loc[fp_mask, "fp_point"] = 1

                    output_path = (
                        Path(output_folder)
                        / detection_metrics_matching_method
                        / algorithm
                        / dataset_name
                        / f"{file_id}{resolution_str}.laz"
                    )
                    output_path.parent.mkdir(exist_ok=True, parents=True)
                    point_cloud.to(output_path)


def export_point_cloud_segmentation_results(  # pylint: disable=too-many-locals,too-many-statements
    dataset_folder: str,
    instance_segmentation_folder: str,
    per_file_metrics_folder: str,
    output_folder: str,
    algorithms: Optional[Union[str, List[str]]],
    *,
    target_ids: Optional[Union[int, List[int]]] = None,
    datasets: Optional[Union[str, List[str]]] = None,
    subset: Literal["train", "val", "dev", "test"] = "test",
    voxel_sizes: Union[float, List[float]] = -1,
    segmentation_metrics_matching_method: str = "for_ai_net_coverage",
    invalid_instance_id: int = 0,
):
    """
    Exports the processed point clouds with columns :code:`tp`, code:`fp`, and :code:`fn`, indicating which points
    are true positives, false positives, and false negatives with respect to the pointwise segmentation of a given tree,
    respectively.
    """
    algorithms, algorithm_names = _get_algorithms(algorithms=algorithms)
    dataset_objects = _get_datasets(dataset_folder, datasets=datasets, subset=subset)
    evaluation_voxel_sizes = _get_voxel_sizes(voxel_sizes=voxel_sizes)

    for algorithm in algorithms:
        algorithm_name = algorithm_names.get(algorithm, algorithm)
        print("\n" + "-" * 60 + f"\nExport results of {algorithm_name}\n" + "-" * 60, "\n")
        algorithm_folder = Path(instance_segmentation_folder) / algorithm
        for voxel_size in evaluation_voxel_sizes:
            if voxel_size > 0:
                resolution_str = f"_{int(voxel_size * 100)}_cm"
            else:
                resolution_str = ""

            for dataset_name, dataset in dataset_objects.items():
                print(dataset_name)
                dataset_folder_path = Path(algorithm_folder) / dataset_name
                for file_id, _ in dataset.files():
                    print(f"  {file_id}")

                    path_args: Dict[str, Any] = {
                        "metrics_folder": Path(per_file_metrics_folder) / "instance_segmentation",
                        "matching_method": segmentation_metrics_matching_method,
                        "file_id": file_id,
                        "description": "",
                        "voxel_size": voxel_size,
                        "prefix": "matched_predicted_ids",
                        "suffix": "npy",
                        "algorithm": algorithm,
                        "dataset": dataset_name,
                        "repetition_idx": 0,
                    }
                    matched_predicted_ids_file = _get_metrics_file_path(**path_args)
                    if not matched_predicted_ids_file.exists():
                        path_args["repetition_idx"] = None
                        matched_predicted_ids_file = _get_metrics_file_path(**path_args)

                    matched_predicted_ids = np.load(matched_predicted_ids_file)

                    point_cloud = read((dataset_folder_path / file_id).with_suffix(".laz"))

                    target_instance_ids = point_cloud["instance_id"].to_numpy()
                    consecutive_target_instance_ids = make_labels_consecutive(
                        target_instance_ids, ignore_id=invalid_instance_id
                    )
                    if (target_instance_ids != consecutive_target_instance_ids).any():
                        raise ValueError("Target instance IDs must be consecutive.")
                    del consecutive_target_instance_ids

                    prediction_instance_ids = point_cloud["instance_id_prediction"].to_numpy()
                    consecutive_prediction_instance_ids = make_labels_consecutive(
                        prediction_instance_ids, ignore_id=invalid_instance_id
                    )
                    if (prediction_instance_ids != consecutive_prediction_instance_ids).any():
                        raise ValueError("Predicted instance IDs must be consecutive.")
                    del consecutive_prediction_instance_ids

                    unique_target_ids = np.unique(target_instance_ids)
                    unique_target_ids = unique_target_ids[unique_target_ids != invalid_instance_id]

                    if target_ids is None:
                        target_ids = unique_target_ids
                    elif isinstance(target_ids, int):
                        target_ids = [target_ids]
                    target_ids = cast(List[int], target_ids)

                    for target_id in target_ids:
                        target_idx = np.argwhere(unique_target_ids == target_id)
                        assert len(target_idx) == 1
                        predicted_id = matched_predicted_ids[target_idx].reshape(1)[0]

                        tp_mask = np.logical_and(
                            target_instance_ids == target_id, prediction_instance_ids == predicted_id
                        )
                        fp_mask = np.logical_and(
                            target_instance_ids != target_id, prediction_instance_ids == predicted_id
                        )
                        fn_mask = np.logical_and(
                            target_instance_ids == target_id, prediction_instance_ids != predicted_id
                        )

                        point_cloud["tp"] = 0
                        point_cloud["fp"] = 0
                        point_cloud["fn"] = 0

                        point_cloud.loc[tp_mask, "tp"] = 1
                        point_cloud.loc[fp_mask, "fp"] = 1
                        point_cloud.loc[fn_mask, "fn"] = 1

                        output_path = (
                            Path(output_folder)
                            / segmentation_metrics_matching_method
                            / algorithm
                            / dataset_name
                            / f"{file_id}_tree_{target_id}_{resolution_str}.laz"
                        )
                        output_path.parent.mkdir(exist_ok=True, parents=True)
                        point_cloud.to(output_path)


if __name__ == "__main__":
    fire.Fire(
        {
            "compute_metrics_per_file": compute_metrics_per_file,
            "group_metrics": group_metrics,
            "export_metrics_for_paper": export_metrics_for_paper,
            "export_metrics_boxplot": export_metrics_boxplot,
            "export_metrics_numerical_predictors": export_metrics_numerical_predictors,
            "export_computational_metrics": export_computational_metrics,
            "export_computational_metrics_boxplot": export_computational_metrics_boxplot,
            "export_detailed_computational_metrics_tree_x": export_detailed_computational_metrics_tree_x,
            "export_point_cloud_detection_results": export_point_cloud_detection_results,
            "export_point_cloud_segmentation_results": export_point_cloud_segmentation_results,
        }
    )
