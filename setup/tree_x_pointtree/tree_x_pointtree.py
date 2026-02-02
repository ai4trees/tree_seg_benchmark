"""Script to process point cloud files with TreeX (pointtree)."""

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

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str,
    output_dir: str,
    performance_metrics_file: Optional[str] = None,
    config: Optional[str] = None,
    preset: Optional[str] = None,
    visualization_folder: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with TreeX.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
        config: Path to a YAML file containing keyword arguments to pass to the TreeXAlgorithm class.
        preset: Preset of the TreeXAlgorithm to be used: `"Original"` | `"TLS"` | `"ULS"`. If both a config file and a
            preset are provided, the entries from the config file overwrite the preset.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tmp_dir_path = output_dir_path / str(uuid.uuid4())

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)
        tmp_dir_path.mkdir(exist_ok=True, parents=True)

        file_name = Path(input_file).name
        file_stem = Path(input_file).stem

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

        command = [
            "/workspace/venv_tree_x_pointtree/bin/python",
            "/workspace/run_tree_x.py",
            str(point_cloud_path.resolve()),
            str(tmp_dir_path.resolve()),
        ]
        if config is not None:
            command.extend(["--config", config])
        if preset is not None:
            command.extend(["--preset", preset])
        if visualization_folder is not None:
            command.extend(["--visualization_folder", visualization_folder])

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path("/workspace").resolve(), shell=False)

        output_file_path = (tmp_dir_path / file_stem).with_suffix(".laz")

        input_point_cloud = read(input_file)
        predicted_point_cloud = read(output_file_path)

        input_point_cloud["instance_id_prediction"] = predicted_point_cloud["instance_id_prediction"]

        input_point_cloud.to(output_dir_path / file_name)
        os.remove(output_file_path)
        shutil.move(
            tmp_dir_path / f"{file_stem}_detailed_performance_metrics.csv",
            output_dir_path / f"{file_stem}_detailed_performance_metrics.csv",
        )

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
