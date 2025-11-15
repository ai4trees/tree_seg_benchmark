"""Script to process point cloud files with RayCloudTools."""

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
from scipy.spatial import KDTree

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    input_file: str, output_dir: str, performance_metrics_file: Optional[str] = None
) -> None:
    """
    Script to process point cloud files with RayCloudTools.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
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
        # remove instance ID to ensure that a LAS file with version < 1.4 is created
        # since raycloudtools does not support version 1.4
        columns_to_keep = ["x", "y", "z", "gps_time"]
        if "intensity" in point_cloud.columns and point_cloud["intensity"].max() > 0:
            intensities = point_cloud["intensity"].to_numpy().astype(np.uint16)
            if intensities.max() <= 255:
                point_cloud["intensity"] = intensities / 255 * 65535
            columns_to_keep.append("intensity")
        if "gps_time" not in point_cloud.columns:
            point_cloud["gps_time"] = 0
        point_cloud = point_cloud[columns_to_keep]  # type: ignore[assignment]
        offset = point_cloud.xyz().mean(axis=0)
        point_cloud[["x", "y", "z"]] = point_cloud.xyz() - offset
        point_cloud.to(point_cloud_path)

        if "intensity" in point_cloud.columns:
            import_command = ["rayimport", str(Path(point_cloud_path).resolve()), "0,0,0"]
        else:
            import_command = ["rayimport", str(Path(point_cloud_path).resolve()), "0,0,0", "--max_intensity", "0"]
        del point_cloud

        imported_point_cloud_path = (tmp_dir_path / file_stem).with_suffix(".ply")

        ground_extraction_command = ["rayextract", "terrain", str(imported_point_cloud_path.resolve())]

        terrain_path = (tmp_dir_path / f"{file_stem}_mesh").with_suffix(".ply")

        tree_extraction_command = [
            "rayextract",
            "trees",
            str(imported_point_cloud_path.resolve()),
            str(terrain_path.resolve()),
        ]

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(import_command, check=True, text=True, cwd=Path(tmp_dir_path).resolve(), shell=False)
            subprocess.run(
                ground_extraction_command, check=True, text=True, cwd=Path(tmp_dir_path).resolve(), shell=False
            )
            try:
                subprocess.run(
                    tree_extraction_command,
                    check=True,
                    text=True,
                    cwd=Path(tmp_dir_path).resolve(),
                    shell=False,
                    capture_output=True,
                )
            except subprocess.CalledProcessError as error:
                if not "0 trees saved" in error.stdout:
                    raise error

        output_file_path = (tmp_dir_path / f"{file_stem}_segmented").with_suffix(".ply")

        input_point_cloud = read(input_file)
        predicted_instance_ids = np.zeros(len(input_point_cloud), dtype=np.uint32)

        if output_file_path.exists():
            predicted_point_cloud = read(output_file_path)

            rgb_values = predicted_point_cloud[["red", "green", "blue"]].to_numpy()
            for idx, rgb_value in enumerate(np.unique(rgb_values, axis=0)):
                predicted_instance_ids[(rgb_values == rgb_value).all(axis=-1)] = idx
        input_point_cloud["instance_id_prediction"] = predicted_instance_ids

        has_instance_label = input_point_cloud["instance_id_prediction"] != 0
        kd_tree = KDTree(input_point_cloud.xyz()[has_instance_label])
        neighbor_dists, neighbor_indices = kd_tree.query(input_point_cloud.xyz(), k=1, workers=-1)
        max_dist = 0.15
        mask = neighbor_dists <= max_dist
        original_point_indices = np.arange(len(input_point_cloud), dtype=np.int64)[has_instance_label]
        input_point_cloud.loc[mask, "instance_id_prediction"] = input_point_cloud["instance_id_prediction"].to_numpy()[
            original_point_indices[neighbor_indices[mask]]  # type: ignore[index]
        ]
        input_point_cloud.to(output_dir_path / file_name)
    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
