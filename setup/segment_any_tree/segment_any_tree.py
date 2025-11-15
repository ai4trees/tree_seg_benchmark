"""Script to process point cloud files with SegmentAnyTree."""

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
    source_dir: str = "/workspace/SegmentAnyTree",
    performance_metrics_file: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with SegmentAnyTree.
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
    tmp_output_dir_path = tmp_dir_path / "output"

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)

        tmp_dir_path.mkdir(exist_ok=True, parents=True)
        tmp_input_dir_path.mkdir(exist_ok=True, parents=True)
        tmp_output_dir_path.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        # ensure that the Python installation from the correct venv is used
        env = os.environ.copy()
        env["PATH"] = env["PATH"].replace("/workspace/venv_utils/bin", "/workspace/venv_segment_any_tree/bin")

        point_cloud_path = (tmp_input_dir_path / file_stem).with_suffix(".laz")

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

        # replace CRLF by LF since this is needed to run the scripts under Linux
        inference_script_path = Path(source_dir) / "run_inference.sh"
        with open(inference_script_path, "r", encoding="utf-8") as f:
            inference_script = f.read()

        eval_config_path = Path(source_dir) / "conf/eval.yaml"
        with open(eval_config_path, "r", encoding="utf-8") as f:
            eval_config = f.read()

        eval_config = eval_config.replace(
            'checkpoint_dir: "/home/nibio/mutable-outside-world/model_file"',
            f'checkpoint_dir: "{str(Path(source_dir) / "model_file")}"',
        )
        eval_config_path = tmp_input_dir_path / "eval.yaml"
        with open(eval_config_path, "w", encoding="utf-8") as f:
            f.write(eval_config)

        inference_script = inference_script.replace('"$SCRIPT_DIR/conf/eval.yaml"', str(eval_config_path.resolve()))
        inference_script = inference_script.replace("python3", "/workspace/venv_segment_any_tree/bin/python")
        inference_script = inference_script.replace(
            'SCRIPT_DIR="/home/nibio/mutable-outside-world"', f"SCRIPT_DIR='{str(Path(source_dir).resolve())}'"
        )
        inference_script = inference_script.replace("\r\n", "\n")
        inference_script_path = tmp_input_dir_path / "run_inference.sh"
        with open(inference_script_path, "w", encoding="utf-8") as f:
            f.write(inference_script)

        st = os.stat(inference_script_path)
        os.chmod(inference_script_path, st.st_mode | stat.S_IEXEC)

        command = [
            str(inference_script_path.resolve()),
            str(tmp_input_dir_path.resolve()),
            str(tmp_output_dir_path.resolve()),
        ]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False, env=env)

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
