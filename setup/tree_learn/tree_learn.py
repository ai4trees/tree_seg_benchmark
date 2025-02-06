"""Script to process point cloud files with TreeLearn."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Optional

if "linux" in sys.platform:
    import resource

import fire
import numpy as np
import pandas as pd
from pointtorch import read
import yaml


def run_tree_learn(
    input_file: str, output_dir: str, source_dir: str, performance_metrics_file: Optional[str] = None
) -> None:
    """
    Script to process point cloud files with TreeLearn.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the TreeLearn source code.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
    """

    if performance_metrics_file is not None and not "linux" in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    # the script expectes the pipeline file to be in the same directory
    config_path = Path(__file__).parent / "pipeline.yaml"
    config_target_path = output_dir_path / "pipeline.yaml"

    shutil.copy(config_path, config_target_path)

    with open(config_target_path, "r") as file:
        config = yaml.safe_load(file)
        config["forest_path"] = str(Path(input_file).resolve())
        config["save_cfg"]["results_dir"] = str(Path(output_dir).resolve())
    with open(config_target_path, "w") as file:
        yaml.dump(config, file)

    command = [
        "/workspace/venv_tree_learn/bin/python",
        "tools/pipeline/pipeline.py",
        "--config",
        str(config_target_path.resolve()),
    ]

    if "linux" in sys.platform:
        start_usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    start_wall_clock_time = time.perf_counter()
    subprocess.run(command, check=True, text=True, cwd=source_dir, shell=False)
    end_wall_clock_time = time.perf_counter()
    if "linux" in sys.platform:
        end_usage = resource.getrusage(resource.RUSAGE_CHILDREN)

    if "linux" in sys.platform:
        user_time = end_usage.ru_utime - start_usage.ru_utime  # User CPU time
        system_time = end_usage.ru_stime - start_usage.ru_stime  # System CPU time
        cpu_time = user_time + system_time
        maximum_rss = end_usage.ru_maxrss
    else:
        cpu_time = np.nan
        maximum_rss = np.nan

    wall_clock_time = end_wall_clock_time - start_wall_clock_time

    runtime_metrics = {
        "Wall Clock Time [s]": np.round(wall_clock_time, 2),
        "CPU Time [s]": np.round(cpu_time, 2),
        "Maximum Resident Set Size [MB]": np.round(maximum_rss / 1e6, 2),
    }

    pd.DataFrame([runtime_metrics]).to_csv(performance_metrics_file, index=False)

    file_name = Path(input_file).with_suffix(".laz").stem
    output_file_path = output_dir_path / "full_forest" / file_name

    input_point_cloud = read(input_file)
    predicted_point_cloud = read(output_file_path)

    input_point_cloud["instance_id_prediction"] = predicted_point_cloud["treeID"]
    input_point_cloud["classification_prediction"] = predicted_point_cloud["classification"]

    input_point_cloud.to(output_dir_path / file_name)
    os.remove(output_file_path)

    if len(os.listdir(output_dir_path / "full_forest")) == 0:
        shutil.rmtree(output_dir_path / "full_forest")


if __name__ == "__main__":
    fire.Fire(run_tree_learn)
