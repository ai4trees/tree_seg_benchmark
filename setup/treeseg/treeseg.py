"""Script to process point cloud files with treeseg."""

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
from scipy.spatial import KDTree
import yaml

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements
    input_file: str, output_dir: str, performance_metrics_file: Optional[str] = None
) -> None:
    """
    Script to process point cloud files with R implementation of treeseg.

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

        config_path = Path(__file__).parent / "config.yaml"

        with open(config_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        file_name = Path(input_file).stem

        point_cloud_path = (tmp_dir_path / file_name).with_suffix(".pcd")

        point_cloud = read(input_file)

        columns_to_keep = ["x", "y", "z"]
        point_cloud = point_cloud[columns_to_keep]  # type: ignore[assignment]
        offset = point_cloud.xyz().mean(axis=0)
        point_cloud[["x", "y", "z"]] = point_cloud.xyz() - offset
        point_cloud[["x", "y", "z"]] = point_cloud[["x", "y", "z"]].astype(np.float32)
        point_cloud.to(point_cloud_path)

        min_x = point_cloud.xyz()[:, 0].min()
        max_x = point_cloud.xyz()[:, 0].max()
        min_y = point_cloud.xyz()[:, 1].min()
        max_y = point_cloud.xyz()[:, 1].max()
        del point_cloud

        downsampling_command = [
            "thin",
            str(config["general"]["downsampling_voxel_size"]),
            str(Path(point_cloud_path).resolve()),
        ]

        downsampled_point_cloud_path = point_cloud_path.parent / f"{file_name}.tile.thin.{file_name}.pcd"
        dtm_path = point_cloud_path.parent / f"{file_name}.dtm.dat"

        getdtmslice_command = [
            "getdtmslice",
            str(config["getdtmslice"]["resolution"]),
            str(config["getdtmslice"]["z_quantile"]),
            str(config["getdtmslice"]["min_z_slice"]),
            str(config["getdtmslice"]["max_z_slice"]),
            str(downsampled_point_cloud_path.resolve()),
            ">",
            str(dtm_path.resolve()),
        ]

        bounding_box_path = point_cloud_path.parent / f"{file_name}.coords.dat"

        with open(bounding_box_path, "w", encoding="utf-8") as f:
            f.write(" ".join([str(min_x), str(max_x), str(min_y), str(max_y)]))

        slice_path = point_cloud_path.parent / f"{file_name}.slice.pcd"

        findstems_command = [
            "findstems",
            str(config["findstems"].get("smoothness", config["general"]["smoothness"])),
            str(config["findstems"]["min_trunk_diameter"]),
            str(config["findstems"]["max_trunk_diameter"]),
            str(bounding_box_path.resolve()),
            str(slice_path.resolve()),
        ]

        cluster_path = f"{str(Path(point_cloud_path.parent.resolve()))}/{file_name}.cluster.?.pcd"

        segmentstem_command = " ".join(
            [
                "segmentstem",
                str(config.get("segmentstem", {}).get("smoothness", config["general"]["smoothness"])),
                cluster_path,
                str(downsampled_point_cloud_path),
            ]
        )

        stem_path = f"{str(point_cloud_path.parent.resolve())}/{file_name}.stem.*.pcd"

        getcrownvolume_command = " ".join(
            [
                "getcrownvolume",
                str(config["getcrownvolume"]["min_z_crown"]),
                stem_path,
                str(downsampled_point_cloud_path.resolve()),
            ]
        )

        crown_volume_path = f"{point_cloud_path.parent.resolve()}/{file_name}.volume.*.pcd"

        segmentcrown_command = " ".join(
            [
                "segmentcrown",
                str(config.get("segmentcrown", {}).get("smoothness", config["general"]["smoothness"])),
                crown_volume_path,
            ]
        )

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(downsampling_command, check=True, text=True, cwd=tmp_dir_path.resolve(), shell=False)
            subprocess.run(getdtmslice_command, check=True, text=True, cwd=tmp_dir_path.resolve(), shell=False)
            subprocess.run(findstems_command, check=True, text=True, cwd=tmp_dir_path.resolve(), shell=False)
            subprocess.run(segmentstem_command, check=True, text=True, cwd=tmp_dir_path.resolve(), shell=True)
            subprocess.run(getcrownvolume_command, check=True, text=True, cwd=tmp_dir_path.resolve(), shell=True)
            subprocess.run(segmentcrown_command, check=True, text=True, cwd=tmp_dir_path.resolve(), shell=True)

        input_point_cloud = read(input_file)
        predicted_instance_ids = np.zeros(len(input_point_cloud), dtype=np.uint32)

        output_files = [f for f in os.listdir(tmp_dir_path) if re.match(re.escape(file_name) + r"_\d+.pcd", f)]

        kdtree = KDTree(input_point_cloud.xyz())

        for idx, file_path in enumerate(output_files):
            predicted_point_cloud = read(tmp_dir_path / file_path)
            neighbor_dists, neighbor_indices = kdtree.query(predicted_point_cloud.xyz() + offset, k=1)
            neighbor_indices = neighbor_indices[neighbor_dists <= 0.001]  # type: ignore[index]
            predicted_instance_ids[neighbor_indices] = idx + 1
        input_point_cloud["instance_id_prediction"] = predicted_instance_ids

        input_point_cloud.to((output_dir_path / file_name).with_suffix(".laz"))
    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
