"""Script to process point cloud files with TreeIsoNet."""

import contextlib
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from typing import ContextManager, Optional
import uuid

import fire
import numpy as np
from pointtorch import read
from pointtorch.operations.numpy import make_labels_consecutive
from scipy.spatial import KDTree

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str,
    output_dir: str,
    source_dir: str = "/workspace/TreeAIBox",
    performance_metrics_file: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with TreeIsoNet.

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
    tmp_input_dir_path = tmp_dir_path / "input"
    tmp_input_dir_train_val = tmp_input_dir_path / "train"
    tmp_input_dir_test = tmp_input_dir_path / "test"
    tmp_output_dir_path = tmp_dir_path / "output"

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)

        tmp_input_dir_train_val.mkdir(exist_ok=True, parents=True)
        tmp_input_dir_test.mkdir(exist_ok=True, parents=True)
        tmp_output_dir_path.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        # ensure that the Python installation from the correct venv is used
        env = os.environ.copy()
        env["PATH"] = env["PATH"].replace("/workspace/venv_utils/bin", "/workspace/venv_forest_former_3d/bin")

        point_cloud_path = (tmp_input_dir_test / file_stem).with_suffix(".ply")

        point_cloud = read(input_file)
        columns_to_keep = ["x", "y", "z"]
        if "intensity" in point_cloud.columns:
            columns_to_keep.append("intensity")
        point_cloud = point_cloud[columns_to_keep]  # type: ignore[assignment]
        offset = point_cloud.xyz().mean(axis=0)
        point_cloud[["x", "y", "z"]] = point_cloud.xyz() - offset
        point_cloud["semantic_seg"] = np.ones(len(point_cloud), dtype=np.int64)
        point_cloud["treeID"] = np.zeros(len(point_cloud), dtype=np.int64)
        point_cloud.to(point_cloud_path)
        del point_cloud

        with open(tmp_input_dir_test / "test_list.txt", mode="w", encoding="utf-8") as f:
            f.write(point_cloud_path.name)

        preprocessing_command_1 = [
            "python",
            "/workspace/ForestFormer3D/data/ForAINetV2/batch_load_ForAINetV2_data.py",
            "--test_forainetv2_dir",
            "test",
            "--test_scan_names_file",
            "test/test_list.txt",
        ]
        preprocessing_command_2 = ["python", "/workspace/ForestFormer3D/tools/create_data_forainetv2.py", "forainetv2"]

        inference_command = [
            "python" "/workspace/ForestFormer3D/tools/test.py",
            "/workspace/ForestFormer3D/configs/oneformer3d_qs_radius16_qp300_2many.py",
            "/workspace/forest_former_3d_epoch_3000_fix.pth",
        ]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(
                preprocessing_command_1, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env
            )
            subprocess.run(
                preprocessing_command_2, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env
            )
            subprocess.run(
                inference_command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env
            )

        output_file_path = tmp_output_dir_path / f"final_results/{file_stem.replace('-', '_')}_out.laz"

        if not output_file_path.exists():
            output_file_path = output_file_path.with_suffix(".las")

        output_point_cloud = read(output_file_path)
        input_point_cloud = read(input_file)

        kd_tree = KDTree(output_point_cloud.xyz() + offset)
        _, neighbor_indices = kd_tree.query(input_point_cloud.xyz(), k=1, workers=-1)

        input_point_cloud["classification_prediction"] = output_point_cloud["PredSemantic"].to_numpy()[neighbor_indices]
        input_point_cloud["instance_id_prediction"] = make_labels_consecutive(
            output_point_cloud["PredInstance"].to_numpy()[neighbor_indices], ignore_id=0, start_id=1
        )

        input_point_cloud.to(output_dir_path / file_name)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
