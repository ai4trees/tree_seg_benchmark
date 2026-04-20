"""Script to process point cloud files with TreeisoNet."""

import contextlib
from pathlib import Path
import shutil
import subprocess
import sys
from typing import ContextManager, Literal, Optional
import uuid

import fire
import numpy as np
from pointtorch import read
from pointtorch.operations.numpy import make_labels_consecutive
import torch

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals, too-many-statements, too-many-branches
    input_file: str,
    output_dir: str,
    scanner_type: Literal["tls", "uav", "als"],
    source_dir: str = "/workspace/TreeAIBox",
    model_dir: str = "/workspace/models",
    clean_stem_noise: bool = False,
    performance_metrics_file: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with TreeIsoNet.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        scanner_type: Scanner type used to collect the input data: :code:`"tls"` | :code:`"uav"` | :code:`"als"`.
        source_dir: Path of the directory containing the TreeAIBox source code.
        model_dir: Path of the directory containing the model checkpoints.
        clean_stem_noise: Whether small stem clusters should be filtered out using connected component analysis.
            Defaults to :code:`False`.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tmp_dir_path = output_dir_path / str(uuid.uuid4())
    tmp_results_dir_path = tmp_dir_path / "results"

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)

        tmp_results_dir_path.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        point_cloud_path = (tmp_dir_path / file_stem).with_suffix(".laz")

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
        point_cloud["semantic_seg"] = np.ones(len(point_cloud), dtype=np.int64)
        point_cloud["treeID"] = np.zeros(len(point_cloud), dtype=np.int64)
        point_cloud.to(point_cloud_path)
        del point_cloud

        if scanner_type == "tls":
            scene_type = "boreal"
        elif scanner_type == "uav":
            scene_type = "mixedwood"
        elif scanner_type == "als":
            scene_type = "reclamation"
        else:
            raise ValueError(f"Invalid scanner type: {scanner_type}.")

        command = [
            "/workspace/venv_treeiso_net/bin/python",
            "treeiso_net_cli.py",
            "segment_point_cloud",
            str(point_cloud_path.resolve()),
            str(tmp_results_dir_path.resolve()),
            source_dir,
            model_dir,
            scanner_type,
            scene_type,
        ]
        if not torch.cuda.is_available():
            command.extend(["--use_gpu", "False"])

        if clean_stem_noise:
            command.append("--clean_stem_noise")

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(
                command,
                check=True,
                text=True,
                cwd=Path(source_dir).resolve(),
                shell=False,
            )

        output_file_path = (tmp_results_dir_path / file_stem).with_suffix(".laz")

        output_point_cloud = read(output_file_path)
        input_point_cloud = read(input_file)

        input_point_cloud["classification_prediction"] = output_point_cloud["treefilter"].to_numpy()
        input_point_cloud["instance_id_prediction"] = make_labels_consecutive(  # type: ignore[assignment]
            output_point_cloud["itc"].to_numpy(), ignore_id=0, start_id=1
        )

        input_point_cloud.to(output_dir_path / file_name)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
