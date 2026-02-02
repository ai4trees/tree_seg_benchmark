"""Script to process point cloud files with TreeLearn."""

import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import ContextManager, Optional
import uuid

import fire
import numpy as np
from pointtorch import read
import yaml

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str, output_dir: str, source_dir: str = "TreeLearn", performance_metrics_file: Optional[str] = None
) -> None:
    """
    Script to process point cloud files with TreeLearn.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the TreeLearn source code. Defaults to :code:`./TreeLearn`
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # TreeLearn assumes that the parent of the directory in which the input file is located is the base directory where
    # the intermediate files should be stored. To be able to safely delete those intermediate files after running,
    # TreeLearn, two nested directories are created and the input point cloud is copied into this directory
    tmp_dir_outer_path = output_dir_path / str(uuid.uuid4())

    try:
        tmp_dir_path = tmp_dir_outer_path / str(uuid.uuid4())
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)
        tmp_dir_path.mkdir(exist_ok=True, parents=True)

        file_name = Path(input_file).name
        file_stem = Path(input_file).stem

        # the script expects the pipeline file to be in the same directory
        config_path = Path(__file__).parent / "pipeline.yaml"
        config_target_path = tmp_dir_path / "pipeline.yaml"

        shutil.copyfile(config_path, config_target_path)

        point_cloud_path = tmp_dir_path / Path(input_file).name

        point_cloud = read(input_file)
        columns_to_keep = ["x", "y", "z"]
        if "intensity" in point_cloud.columns and point_cloud["intensity"].max() > 0:
            intensities = point_cloud["intensity"].to_numpy().astype(np.uint16)
            if intensities.max() <= 255:
                point_cloud["intensity"] = intensities / 255 * 65535
            columns_to_keep.append("intensity")
        point_cloud = point_cloud[columns_to_keep]  # type: ignore[assignment]
        offset = point_cloud.xyz().mean(axis=0)
        point_cloud[["x", "y", "z"]] = point_cloud.xyz() - offset
        point_cloud.to(point_cloud_path)
        del point_cloud

        with open(config_target_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
            config["forest_path"] = str(point_cloud_path.resolve())
            config["save_cfg"]["results_dir"] = str(Path(tmp_dir_path).resolve())
        with open(config_target_path, "w", encoding="utf-8") as file:
            yaml.dump(config, file)

        command = [
            "/workspace/venv_tree_learn/bin/python",
            "tools/pipeline/pipeline.py",
            "--config",
            str(config_target_path.resolve()),
        ]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False)

        output_file_path = tmp_dir_path / "full_forest" / file_name

        input_point_cloud = read(input_file)
        predicted_point_cloud = read(output_file_path)

        input_point_cloud["instance_id_prediction"] = predicted_point_cloud["treeID"]
        input_point_cloud["classification_prediction"] = predicted_point_cloud["classification"]

        input_point_cloud.to(output_dir_path / file_name)
        os.remove(output_file_path)

        shutil.copyfile(
            tmp_dir_outer_path / "documentation/log_pipeline.txt", output_dir_path / f"{file_stem}_logs.txt"
        )
    finally:
        shutil.rmtree(tmp_dir_outer_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
