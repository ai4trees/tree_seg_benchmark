"""Script to process point cloud files with pointtorch."""

import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any, cast, ContextManager, Dict, List, Optional, Union
import uuid

import fire
import numpy as np
from pointtorch import read

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_files: Union[str, Path, List[Union[str, Path]]],
    output_dir: Union[str, Path],
    source_dir: Union[str, Path] = "/workspace/pointtorch_dev",
    performance_metrics_file: Optional[str] = None,
    config: Optional[Union[str, Path]] = None,
    checkpoint_path: Optional[str] = None,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Script to process point cloud files with pointtorch.

    Args:
        input_files: Path of the point cloud files to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the pointtorch_dev source code.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
        config: Path to a YAML file containing the prediction configuration for pointtorch.
        checkpoint_path: Path of the model checkpoint file.
        config_overrides: Override options for the model configuration.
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

        tmp_output_dir = tmp_dir_path / "output"

        config_path = "/workspace"
        config_name = "predict"

        if config is not None:
            config_path = str(Path(config).parent)
            config_name = Path(config).stem

        command = [
            "/workspace/venv_pointtree_former/bin/python",
            f"{source_dir}/scripts/predict.py",
            "--config-path",
            config_path,
            "--config-name",
            config_name,
            f"output_dir={str(tmp_output_dir.resolve())}",
            f"log_dir={str(log_dir.resolve())}",
        ]
        if checkpoint_path is not None:
            command.append(f"ckpt_path={checkpoint_path}")
        if config_overrides is not None:
            command.extend([f"{param_name}={param_value}" for param_name, param_value in config_overrides.items()])

        dataset_dir = tmp_dir_path / "dataset"
        if config_overrides is not None:
            if "cache_dir" not in config_overrides:
                command.append(f"cache_dir={str(cache_dir.resolve())}")
            else:
                dataset_dir = Path(cast(str, config_overrides.get("cache_dir"))) / "dataset"
        command.append(f"dataset.directory={str(dataset_dir.resolve())}")

        input_dir = dataset_dir / "unprocessed/test"
        input_dir.mkdir(exist_ok=True, parents=True)

        if not isinstance(input_files, list):
            input_files = [input_files]

        for input_file in input_files:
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
            point_cloud = point_cloud[columns_to_keep]
            offset = point_cloud.xyz().mean(axis=0)
            point_cloud[["x", "y", "z"]] = point_cloud.xyz() - offset
            point_cloud.to(point_cloud_path)
            del point_cloud

        output_dir_path.mkdir(exist_ok=True, parents=True)
        if performance_metrics_file is not None:
            Path(performance_metrics_file).parent.mkdir(exist_ok=True, parents=True)

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path("/workspace").resolve(), shell=False)

        for input_file in input_files:
            file_name = Path(input_file).name
            file_stem = Path(input_file).stem

            output_file_path = (tmp_output_dir / "test" / file_stem).with_suffix(".laz")

            input_point_cloud = read(input_file)
            predicted_point_cloud = read(output_file_path)

            input_point_cloud["instance_id_prediction"] = (predicted_point_cloud["instance_id_prediction"] + 1).astype(
                np.uint32
            )
            input_point_cloud["classification_prediction"] = predicted_point_cloud["classification_prediction"].astype(
                np.uint32
            )
            input_point_cloud["classification_prediction_binary"] = predicted_point_cloud[
                "classification_binary_prediction"
            ].astype(np.uint32)

            input_point_cloud.to(output_dir_path / file_name)
            os.remove(output_file_path)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
