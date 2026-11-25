"""Script to process point cloud files with ForestFormer3D."""

import contextlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import ContextManager, Optional
import uuid

import fire
import numpy as np
from pointtorch import read
from pointtorch.operations.numpy import make_labels_consecutive

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str,
    output_dir: str,
    source_dir: str = "/workspace/ForestFormer3D",
    knn_chunk_size: int = 20_000,
    checkpoint_path: str = "/workspace/clean_forestformer/epoch_3000_fix.pth",
    performance_metrics_file: Optional[str] = None,
    profiling_csv_path: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with ForestFormer3D.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the ForestFormer3D source code.
        knn_chunk_size: Chunk size for k-nearest neighbor computation. Defaults to 20000.
        checkpoint_path: Path of the model checkpoint file.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
        profiling_csv_path: Path of the CSV file in which ForestFormer3D's inference profiling results should be
            stored. Defaults to :code:`None`, which means that profiling is disabled.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tmp_dir = output_dir_path / str(uuid.uuid4())

    base_dir = tmp_dir / "forest_former_3d"
    meta_data_dir = base_dir / "meta_data"

    tmp_input_dir = tmp_dir / "input_data"
    tmp_input_dir_test = tmp_input_dir / "test_data"

    tmp_preprocessing_dir = base_dir / "forainetv2_instance_data"
    tmp_output_dir = base_dir / "predictions"

    config_path = tmp_dir / "config.py"

    oneformer_output_dir = Path("/workspace/work_dirs/V3")

    try:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        if oneformer_output_dir.exists():
            shutil.rmtree(oneformer_output_dir)

        meta_data_dir.mkdir(exist_ok=True, parents=True)
        tmp_input_dir_test.mkdir(exist_ok=True, parents=True)
        tmp_output_dir.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        # ensure that the Python installation from the correct venv is used
        env = os.environ.copy()
        env["PATH"] = env["PATH"].replace("/workspace/venv_utils/bin", "/workspace/venv_forest_former_3d/bin")

        # test prefix in file name is needed because ForestFormer3D otherwise does not save predictions
        point_cloud_path = (tmp_input_dir_test / f"test_{file_stem}").with_suffix(".ply")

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
        # create dummy labels for ForestFormer3D dataset
        point_cloud["semantic_seg"] = np.ones(len(point_cloud), dtype=np.int64)
        point_cloud["treeID"] = np.zeros(len(point_cloud), dtype=np.int64)
        point_cloud.to(point_cloud_path)
        del point_cloud

        train_scan_names_file = meta_data_dir / "train_list.txt"
        val_scan_names_file = meta_data_dir / "val_list.txt"
        test_scan_names_file = meta_data_dir / "test_list.txt"

        train_scan_names_file.touch()
        val_scan_names_file.touch()

        with open(test_scan_names_file, mode="w", encoding="utf-8") as f:
            f.write(point_cloud_path.stem)

        # adjust file paths in config
        shutil.copy(Path(source_dir) / "configs/oneformer3d_qs_radius16_qp300_2many.py", config_path)

        with open(config_path, "r", encoding="utf-8") as f:
            config = f.read()

        config = config.replace("chunk = 20_000", f"chunk = {knn_chunk_size}")
        config = config.replace(
            "data_root_forainetv2 = 'data/ForAINetV2/'", f"data_root_forainetv2 = '{base_dir.resolve()}'"
        )
        if profiling_csv_path is not None:
            Path(profiling_csv_path).parent.mkdir(parents=True, exist_ok=True)
            config = re.sub(r"csv_path='[^']*'", f"csv_path='{Path(profiling_csv_path).resolve()}'", config)
        else:
            config = re.sub(r"(profiling=dict\(\s*enabled=)True", r"\1False", config)

        with open(config_path, "w", encoding="utf-8") as f:
            f.write(config)

        preprocessing_command_1 = [
            "python",
            "data/ForAINetV2/batch_load_ForAINetV2_data.py",
            "--output_folder",
            str(tmp_preprocessing_dir.resolve()),
            "--train_scan_names_file",
            str(train_scan_names_file.resolve()),
            "--val_scan_names_file",
            str(val_scan_names_file.resolve()),
            "--test_scan_names_file",
            str(test_scan_names_file.resolve()),
            "--test_forainetv2_dir",
            str(tmp_input_dir_test.resolve()),
        ]
        preprocessing_command_2 = [
            "python",
            "tools/create_data_forainetv2.py",
            "forainetv2",
            "--root-path",
            str(base_dir.resolve()),
            "--out-dir",
            str(base_dir.resolve()),
        ]

        inference_command = ["python", "tools/test.py", str(config_path.resolve()), checkpoint_path]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        print("Inference")

        with profiler:
            subprocess.run(
                preprocessing_command_1, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env
            )
            subprocess.run(
                preprocessing_command_2, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env
            )
            env["PYTHONPATH"] = str(Path(source_dir).resolve())
            subprocess.run(
                inference_command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env
            )

        output_file_path = oneformer_output_dir / f"test_{file_stem}.ply"

        output_point_cloud = read(output_file_path)
        input_point_cloud = read(input_file)

        input_point_cloud["classification_prediction"] = output_point_cloud["semantic_pred"].to_numpy()
        input_point_cloud["instance_id_prediction"] = make_labels_consecutive(  # type: ignore[assignment]
            output_point_cloud["instance_pred"].to_numpy() + 1, ignore_id=0, start_id=1
        )

        input_point_cloud.to(output_dir_path / file_name)

    finally:
        shutil.rmtree(tmp_dir)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
