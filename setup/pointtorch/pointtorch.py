"""Script to process point cloud files with pointtorch."""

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
    source_dir: str = "/workspace/pointtorch_dev",
    performance_metrics_file: Optional[str] = None,
    config: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with pointtorch.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the pointtorch_dev source code.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
        config: Path to a YAML file containing the prediction configuration for pointtorch.
        checkpoint_path: Path of the model checkpoint file.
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
        cache_dir = tmp_dir_path / "cache"
        log_dir = tmp_dir_path / "logs"
        input_dir = tmp_dir_path / "input/unprocessed/test"
        input_dir.mkdir(exist_ok=True, parents=True)

        tmp_output_dir = tmp_dir_path / "output"

        file_name = Path(input_file).name
        file_stem = Path(input_file).stem

        point_cloud_path = input_dir / Path(input_file).name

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

        config_path = "/workspace"
        config_name = "predict"

        if config is not None:
            config_path = Path(config).parent
            config_name = Path(config).stem

        command = [
            "/workspace/venv_pointtorch/bin/python",
            f"{source_dir}/scripts/predict.py",
            "--config-path",
            config_path,
            "--config-name",
            config_name,
            f"output_dir={str(tmp_output_dir.resolve())}",
            f"cache_dir={str(cache_dir.resolve())}",
            f"log_dir={str(log_dir.resolve())}",
            f"dataset.directory={str(input_dir.parent.parent.resolve())}",
        ]
        if checkpoint_path is not None:
            command.append(f"ckpt_path={checkpoint_path}")

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path("/workspace").resolve(), shell=False)

        output_file_path = (tmp_output_dir / "test" / file_stem).with_suffix(".laz")

        input_point_cloud = read(input_file)
        predicted_point_cloud = read(output_file_path)

        input_point_cloud["instance_id_prediction"] = (predicted_point_cloud["instance_id_prediction"] + 1).astype(
            np.uint32
        )
        input_point_cloud["classification_prediction"] = predicted_point_cloud["classification_prediction"].astype(
            np.uint32
        )
        input_point_cloud["coarse_classification_prediction"] = predicted_point_cloud[
            "coarse_classification_prediction"
        ].astype(np.uint32)

        input_point_cloud.to(output_dir_path / file_name)
        os.remove(output_file_path)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
