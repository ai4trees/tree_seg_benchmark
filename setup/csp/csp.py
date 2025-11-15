"""Script to process point cloud files with CSP."""

import contextlib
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
from scipy.spatial import KDTree

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str,
    output_dir: str,
    terrain_classification_threshold: Optional[float] = None,
    voxel_size: Optional[float] = None,
    performance_metrics_file: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with CSP.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        terrain_classification_threshold: Distance above the DTM up to which points are classified as terrain points.
        voxel_size: Segmentation voxel size.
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
        tmp_dir_path.mkdir(exist_ok=True, parents=True)

        file_name = Path(input_file).name
        file_stem = Path(input_file).stem
        point_cloud_path = (tmp_dir_path / file_stem).with_suffix(".laz")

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

        tmp_dir_path_str = str(tmp_dir_path.resolve())
        if not tmp_dir_path_str.endswith("/"):
            tmp_dir_path_str = f"{tmp_dir_path_str}/"

        command = [
            "Rscript",
            "csp_tiled.R",
            f"{file_stem}.laz",
            tmp_dir_path_str,
        ]
        if terrain_classification_threshold is not None:
            command.extend(["--terrain_classification_threshold", str(terrain_classification_threshold)])
        if voxel_size is not None:
            command.extend(["--voxel_size", str(voxel_size)])

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd="/workspace", shell=False)

        processed_point_cloud_path = tmp_dir_path / "segmented.las"
        processed_point_cloud = read(processed_point_cloud_path)

        kd_tree = KDTree(processed_point_cloud.xyz())

        input_point_cloud = read(input_file)

        neighbor_dists, neighbor_indices = kd_tree.query(input_point_cloud.xyz() - offset, k=1)

        max_dist = 0.15
        mask = neighbor_dists <= max_dist

        consecutive_instance_ids = make_labels_consecutive(
            processed_point_cloud["TreeID"].to_numpy(), ignore_id=0, start_id=1
        )

        instance_ids = np.zeros(len(input_point_cloud), dtype=np.uint32)
        instance_ids[mask] = consecutive_instance_ids[np.array(neighbor_indices)[mask]]

        input_point_cloud["instance_id_prediction"] = instance_ids
        input_point_cloud.to((output_dir_path / file_name).with_suffix(".laz"))
    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
