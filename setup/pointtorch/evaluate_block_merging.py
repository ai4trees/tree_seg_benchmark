"""Script to benchmark different block-merging strategies with pointtorch."""

from copy import deepcopy
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Union

import fire
import inflection
import numpy as np
from pointtorch import read
from pointtorch.io import PointCloudReader
from pointtorch.operations.numpy import make_labels_consecutive
import pandas as pd

sys.path.insert(0, ".")
from run_pointtorch import segment_point_cloud


def export_metrics(
    per_run_metrics_folder: Union[str, Path], output_folder: Union[str, Path], target_setting: str
) -> None:
    """
    Exports metrics from the ablation study.

    Args:
        metrics_folder: Path of the directory containing the metrics files for each run.
        output_folder: Path of the directory in which to store the exported metrics.
        target_setting: Setting for which to export the results.
    """

    per_run_metrics_folder = Path(per_run_metrics_folder)
    output_folder = Path(output_folder)

    results = []
    is_float = False

    for file in (Path(per_run_metrics_folder) / "instance_detection/panoptic_segmentation").iterdir():
        if not file.suffix == ".csv":
            continue
        if target_setting is not None and target_setting not in file.stem:
            continue

        experiment_results = {}
        target_value = file.stem.split(f"{target_setting}_", maxsplit=1)[1].split("_")[0]

        try:
            target_value = float(target_value)
            is_float = True
        except ValueError:
            pass

        experiment_results[target_setting] = target_value

        detection_metric_results = pd.read_csv(file)
        assert len(detection_metric_results) == 1
        for metric_name in ["DetectionF1Score", "DetectionPrecision", "DetectionRecall"]:
            experiment_results[metric_name] = float(detection_metric_results[metric_name].iloc[0])
        segmentation_metrics_file_path = Path(metrics_folder) / "instance_segmentation/for_ai_net_coverage" / file.name
        segmentation_metric_results = pd.read_csv(segmentation_metrics_file_path)
        assert len(segmentation_metric_results) == 1
        for metric_name in ["SegmentationMeanIoU", "SegmentationMeanPrecision", "SegmentationMeanRecall"]:
            experiment_results[metric_name] = float(segmentation_metric_results[metric_name].iloc[0])

        results.append(experiment_results)

    results_df = pd.DataFrame(results)

    if is_float:
        results_df.sort_values(by=target_setting)

    results_df.rename({target_setting: inflection.camelize(target_setting)}, axis=1, inplace=True)
    results_df.to_csv(Path(output_folder) / f"metrics_{target_setting}.csv", index=False)


def run_block_merging_ablations(
    input_dir: Union[str, Path],
    output_dir: Union[str, Path],
    source_dir: str,
    checkpoint_path: Optional[str] = None,
    invalid_instance_id: int = 0,
    overwrite_existing: bool = False,
) -> None:
    """
    Runs the ablation study for evaluating the improved overlap-based merging strategy of PointTreeFormer.

    Args:
        input_dir: Path of the directory containing the input point clouds.
        output_dir: Path of the directory in which to store the segmented point clouds.
        source_dir: Path to the directory containing the pointtorch_dev source code.
        config: Path of a configuration file.
        checkpoint_path: Path to the model checkpoint file.
        invalid_instance_id: Instance ID that is assigned to points not belonging to any instance.
        overwrite_existing: Whether existing results should be overwritten by re-running experiments.
    """

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)

    score_merging_baseline_settings = {
        "tile_merger": "score_based",
        "tile_width": 31,
        "buffer_width": 0.5,
        "overlap_width": 27,
    }

    baseline_setting = {
        "tile_merger": "overlap_based",
        "tile_width": 16,
        "buffer_width": 2,
        "overlap_width": 4,
        "merging_threshold": 0.1,
        "merging_criterion": "soft-iou",
        "instance_write_resolution": "probability",
        "mask_write_resolution": "point_probability",
    }

    ablation_settings = {
        "merging_criterion": ["iou", "overlap_smaller", "soft-iou", "soft-overlap_smaller"],
        "instance_write_resolution": ["probability", "preserve_existing"],
        "mask_write_resolution": ["point_probability", "prefer_higher_score"],
        "tile_width": [16, 32, 64, 128],
        "buffer_width": [0, 1, 2, 3, 4],
        "overlap_width": [0.5, 1, 2, 3, 4, 5, 6],
        "merging_threshold": [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    }

    test_files = ["unprocessed/BlueCat_RN_merged_trees_val.ply"]

    # ensure that target instance IDs in the input point clouds are consecutive
    reader = PointCloudReader()
    for file in test_files:
        file_path = Path(input_dir) / file
        if file_path.suffix.removeprefix(".") in reader.supported_file_formats():
            point_cloud = read(file_path)
            point_cloud["treeID"] = make_labels_consecutive(
                point_cloud["treeID"].to_numpy(),
                start_id=invalid_instance_id + 1,
                ignore_id=invalid_instance_id,
                inplace=True,
            )
            point_cloud.to(file_path)

    score_based_merging_settings = deepcopy(baseline_setting)
    score_based_merging_settings.update(score_merging_baseline_settings)
    settings_to_test = [(score_based_merging_settings, "score_based_merging")]
    for setting, values_to_test in ablation_settings.items():
        for param_value in values_to_test:
            param_combination = deepcopy(baseline_setting)
            param_combination[setting] = param_value
            settings_to_test.append((param_combination, setting))

    for idx, (param_combination, target_setting) in enumerate(settings_to_test):
        print("#######################################################")
        print(f"Run {idx}/{len(settings_to_test)}")
        print(param_combination)

        buffer_width = param_combination["buffer_width"]
        tile_width = param_combination["tile_width"] - 2 * buffer_width
        overlap_width = param_combination["overlap_width"]
        tile_stride = tile_width - overlap_width

        total_tile_width = param_combination["tile_width"] + 2 * param_combination["buffer_width"]

        # adjust the number of instance queries to the tile area to make results comparable
        # the default setting of ForestFormer3D is 300 queries for cylinders with 32 m radius
        num_instance_queries = int(np.ceil(300 * (total_tile_width / 32) ** 2))

        print("Number of instance queries", num_instance_queries)
        print("#######################################################")

        if param_combination["merging_criterion"] == "iou" or "soft_iou":
            merging_criterion = "iou"
        else:
            merging_criterion = "overlap_smaller"
        if "soft" in param_combination["merging_criterion"]:
            use_soft_overlap = True
        else:
            use_soft_overlap = False

        if target_setting == "score_based_merging":
            run_output_dir = Path(output_dir) / "merging_score_based"
        else:
            setting_str = str(param_combination[target_setting]).replace("_", "-")
            run_output_dir = Path(output_dir) / f"{target_setting}_{setting_str}"

        config_overrides = {
            "dataset.overwrite_cache": False,
            "cache_dir": input_dir / "pointtorch_cache",
            "dataloading.input_tile_width": tile_width,
            "dataloading.input_buffer_width": buffer_width,
            "dataloading.input_tile_stride": tile_stride,
            "model.oneformer_3d_head.max_instances": num_instance_queries,
            "model.oneformer_3d_head.query_initializers.0.num_instance_queries": 100,
            "model.save_intermediate_inputs_dir": run_output_dir / "inputs",
            "model.save_intermediate_results_dir": run_output_dir / "intermediate_results",
        }

        tile_merger_config: Dict[str, Any]
        if param_combination["tile_merger"] == "score_based":
            config = Path(__file__).parent / "predict_score_based_merging.yaml"
            tile_merger_config = {}
        else:
            config = Path(__file__).parent / "./predict.yaml"
            tile_merger_config = {
                "model.tile_merger.merging_threshold": param_combination["merging_threshold"],
                "model.tile_merger.merging_criterion": merging_criterion,
                "model.tile_merger.use_soft_overlap": use_soft_overlap,
                "model.tile_merger.instance_write_resolution": param_combination["instance_write_resolution"],
                "model.mask_write_resolution": param_combination["mask_write_resolution"],
            }
        config_overrides.update(tile_merger_config)

        try:
            for input_file in test_files:
                if (run_output_dir / input_file).exists() and not overwrite_existing:
                    continue

                segment_point_cloud(
                    input_file=input_dir / input_file,
                    output_dir=run_output_dir,
                    source_dir=source_dir,
                    config=config,
                    checkpoint_path=checkpoint_path,
                    config_overrides=config_overrides,
                )
        except Exception as e:
            print("Run failed.", e)


if __name__ == "__main__":
    fire.Fire(
        {
            "run_block_merging_ablations": run_block_merging_ablations,
            "export_metrics": export_metrics,
        }
    )
