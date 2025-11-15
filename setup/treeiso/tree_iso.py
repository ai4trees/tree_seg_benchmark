"""Script to process point cloud files with treeiso (C++ accelerated Python implementation)."""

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

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals, too-many-statements
    input_file: str,
    output_dir: str,
    performance_metrics_file: Optional[str] = None,
    voxel_size: Optional[float] = 0.02,
    source_dir: str = "/workspace/treeiso/PythonCpp",
) -> None:
    """
    Script to process point cloud files with treeiso (C++ accelerated Python implementation).

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        performance_metrics_file: Path where the file containing the performance metrics should be created. If set to
            :code:`None`, no such file is created. Measuring the performance metrics is only supported for Linux
            systems. Defaults to :code:`None`.
        voxel_size: Voxel size used to downsample the point clouds before processing them with treeiso. If set to
            :code:`None`, no downsampling is done. Defaults to :code:`None`.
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

        env = os.environ.copy()
        env["PYTHONPATH"] = source_dir

        command = [
            "/workspace/venv_treeiso/bin/python",
            "/workspace/run_treeiso.py",
            str(point_cloud_path.resolve()),
            str(tmp_dir_path.resolve()),
        ]
        if voxel_size is not None:
            command.extend(["--voxel-size", str(voxel_size)])

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path("/workspace").resolve(), shell=False, env=env)

        output_file_path = (tmp_dir_path / f"{file_stem}_treeiso").with_suffix(".laz")

        input_point_cloud = read(input_file)
        predicted_point_cloud = read(output_file_path)

        instance_ids = predicted_point_cloud["instance_id_prediction"].to_numpy()

        has_instance_label = instance_ids != 0
        interpolation_indices = np.flatnonzero(~has_instance_label)

        kd_tree = KDTree(input_point_cloud.xyz()[has_instance_label])
        neighbor_dists, neighbor_indices = kd_tree.query(
            input_point_cloud.xyz()[interpolation_indices], k=1, workers=-1
        )
        max_dist = 0.15
        mask = neighbor_dists <= max_dist

        interpolated_instance_ids = instance_ids[has_instance_label][neighbor_indices[mask]]  # type: ignore[index]
        instance_ids[interpolation_indices[mask]] = interpolated_instance_ids
        input_point_cloud["instance_id_prediction"] = instance_ids

        input_point_cloud.to(output_dir_path / file_name)
        os.remove(output_file_path)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
