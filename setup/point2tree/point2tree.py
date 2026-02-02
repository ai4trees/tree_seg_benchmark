"""Script to process point cloud files with Point2Tree."""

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
from scipy.spatial import KDTree
import yaml

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str,
    output_dir: str,
    source_dir: str = "/workspace/Point2tree",
    performance_metrics_file: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with Point2Tree.
    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the Point2Tree source code.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tmp_dir_path = output_dir_path / str(uuid.uuid4())
    semantic_segmentation_dir_path = tmp_dir_path / "semantic_segmentation"
    instance_segmentation_dir_path = tmp_dir_path / "instance_segmentation"

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)

        tmp_dir_path.mkdir(exist_ok=True, parents=True)
        semantic_segmentation_dir_path.mkdir(exist_ok=True, parents=True)
        instance_segmentation_dir_path.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        # ensure that the Python installation from the correct venv is used
        env = os.environ.copy()
        env["PATH"] = env["PATH"].replace("/workspace/venv_utils/bin", "/workspace/venv_point2tree/bin")
        env["PYTHONPATH"] = source_dir

        # the script expects the pipeline file to be in the same directory
        config_path = Path(__file__).parent / "pipeline.yaml"
        config_target_path = tmp_dir_path / "pipeline.yaml"

        point_cloud_path = (semantic_segmentation_dir_path / file_stem).with_suffix(".laz")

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

        shutil.copy(config_path, config_target_path)

        with open(config_target_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
            config["general"]["input_folder"] = str(semantic_segmentation_dir_path.resolve())
            config["general"]["output_folder"] = str(instance_segmentation_dir_path.resolve())
        with open(config_target_path, "w", encoding="utf-8") as file:
            yaml.dump(config, file)

        # replace CRLF by LF since this is needed to run the scripts under Linux
        sem_seg_script_path = Path(source_dir) / "run_bash_scripts/sem_seg_sean.sh"
        with open(sem_seg_script_path, "r", encoding="utf-8") as f:
            sem_seg_script = f.read()

        sem_seg_script.replace("\r\n", "\n")
        with open(sem_seg_script_path, "w", encoding="utf-8") as f:
            f.write(sem_seg_script)

        instance_seg_script_path = Path(source_dir) / "run_bash_scripts/tls.sh"
        with open(instance_seg_script_path, "r", encoding="utf-8") as f:
            instance_seg_script = f.read()

        instance_seg_script.replace("\r\n", "\n")
        with open(instance_seg_script_path, "w", encoding="utf-8") as f:
            f.write(instance_seg_script)

        command = [
            "/workspace/venv_point2tree/bin/python",
            "run.py",
            "--path_to_config_file",
            str(config_target_path.resolve()),
        ]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env)

        output_file_path = (
            instance_segmentation_dir_path
            / "instance_segmented_point_clouds_with_ground"
            / f"{file_stem}.instance_segmented.las"
        )

        input_point_cloud = read(input_file)
        predicted_point_cloud = read(output_file_path)

        kd_tree = KDTree(predicted_point_cloud.xyz() + offset)
        _, neighbor_indices = kd_tree.query(input_point_cloud.xyz(), k=1)

        input_point_cloud["instance_id_prediction"] = predicted_point_cloud["instance_nr"].to_numpy()[neighbor_indices]
        input_point_cloud["classification_prediction"] = predicted_point_cloud["label"].to_numpy()[neighbor_indices]

        input_point_cloud.to(output_dir_path / file_name)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
