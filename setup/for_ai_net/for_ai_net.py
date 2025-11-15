"""Script to process point cloud files with ForAINet."""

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
from pointtorch.operations.numpy import make_labels_consecutive
import torch
import yaml
from scipy.spatial import KDTree

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str, output_dir: str, source_dir: str = "ForAINet", performance_metrics_file: Optional[str] = None
) -> None:
    """
    Script to process point cloud files with ForAINet.
    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the TreeLearn source code.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tmp_dir_path = output_dir_path / str(uuid.uuid4())

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)

        tmp_input_dir_path = tmp_dir_path / "input"
        tmp_point_cloud_dir_path = tmp_input_dir_path / "dataset/raw"
        tmp_output_dir_path = tmp_dir_path / "output"

        tmp_dir_path.mkdir(exist_ok=True, parents=True)
        tmp_point_cloud_dir_path.mkdir(exist_ok=True, parents=True)
        tmp_output_dir_path.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        # ensure that the Python installation from the correct venv is used
        env = os.environ.copy()
        env["PATH"] = env["PATH"].replace("/workspace/venv_utils/bin", "/workspace/venv_segment_any_tree/bin")

        # the point cloud files name must not be "test", to ensure this, we append "input" to the name
        point_cloud_path = (tmp_point_cloud_dir_path / f"{file_stem}_input").with_suffix(".ply")

        point_cloud = read(input_file)
        columns_to_keep = ["x", "y", "z"]
        if "intensity" in point_cloud.columns and point_cloud["intensity"].max() > 0:
            intensities = point_cloud["intensity"].to_numpy().astype(np.uint16)
            if intensities.max() <= 255:
                point_cloud["intensity"] = intensities / 255 * 65535
            columns_to_keep.append("intensity")
        point_cloud = point_cloud[columns_to_keep]  # type: ignore[assignment]
        point_cloud["semantic_seg"] = 1
        point_cloud["treeID"] = 1
        offset = point_cloud.xyz().mean(axis=0)
        point_cloud[["x", "y", "z"]] = point_cloud.xyz() - offset
        point_cloud.to(point_cloud_path)
        del point_cloud

        eval_config_path = Path(source_dir) / "PointCloudSegmentation/conf/eval.yaml"

        checkpoint = torch.load("/workspace/PointGroup-PAPER.pt", map_location="cpu")
        checkpoint["run_config"]["data"]["dataroot"] = str(tmp_input_dir_path.resolve())  # "test"
        checkpoint["run_config"]["data"]["dataset_name"] = "dataset"

        torch.save(checkpoint, tmp_input_dir_path / "PointGroup-PAPER.pt")

        with open(eval_config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)
            config["checkpoint_dir"] = str(tmp_input_dir_path.resolve())  # "/workspace"
            config["data"]["fold"] = [str(point_cloud_path.resolve())]
            config["hydra"]["run"]["dir"] = str(tmp_output_dir_path.resolve())

        eval_config_path = tmp_input_dir_path / "eval.yaml"
        with open(eval_config_path, "w", encoding="utf-8") as file:
            yaml.dump(config, file)

        command = [
            "/workspace/venv_for_ai_net/bin/python",
            "PointCloudSegmentation/eval.py",
            "--config-name",
            str(eval_config_path.resolve()),
        ]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env)

        instance_segmentation_path = tmp_output_dir_path / "Instance_Results_forEval_0.ply"
        semantic_segmentation_path = tmp_output_dir_path / "Semantic_results_forEval_0.ply"

        output_point_cloud_instance_seg = read(instance_segmentation_path)
        output_point_cloud_instance_seg[["x", "y", "z"]] = output_point_cloud_instance_seg.xyz() + offset
        output_point_cloud_sem_seg = read(semantic_segmentation_path)
        output_point_cloud_sem_seg[["x", "y", "z"]] = output_point_cloud_sem_seg.xyz() + offset
        input_point_cloud = read(input_file)

        kd_tree = KDTree(output_point_cloud_instance_seg.xyz())
        _, neighbor_indices = kd_tree.query(input_point_cloud.xyz(), k=1, workers=-1)

        input_point_cloud["classification_prediction"] = output_point_cloud_sem_seg["preds"].to_numpy()[
            neighbor_indices
        ]
        input_point_cloud["instance_id_prediction"] = make_labels_consecutive(
            output_point_cloud_instance_seg["preds"].to_numpy()[neighbor_indices] + 1, ignore_id=0, start_id=1
        )

        input_point_cloud.to(output_dir_path / file_name)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
