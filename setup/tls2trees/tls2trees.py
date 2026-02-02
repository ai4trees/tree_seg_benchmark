"""Script to process point cloud files with TLS2trees."""

import contextlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import cast, ContextManager, Optional
import uuid

import fire
import numpy as np
import numpy.typing as npt
import pandas as pd
from pointtorch import read
from scipy.spatial import KDTree

from tree_seg_benchmark.evaluation import SubprocessProfiler


def segment_point_cloud(  # pylint: disable=too-many-locals,too-many-statements,too-many-branches
    input_file: str,
    output_dir: str,
    source_dir: str = "/workspace/TLS2trees",
    rxp_source_dir: str = "/workspace/rxp-pipeline",
    performance_metrics_file: Optional[str] = None,
    num_workers: int = 10,
) -> None:
    """
    Script to process point cloud files with TLS2trees.
    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the TLS2trees source code.
        rxp_source_dir: Path of the directory containing the source code of the rxp pipeline.
        performance_metrics_file: Path where the file containing the performance metrics should be created. Defaults to
            :code:`None`. Measuring the performance metrics is only supported for Linux systems.
        num_workers: Number of worker processes to use.
    """

    if performance_metrics_file is not None and "linux" not in sys.platform:
        raise ValueError("Measuring the performance is only supported for Linux systems.")

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    tmp_dir_path = output_dir_path / str(uuid.uuid4())
    tmp_input_dir_path = tmp_dir_path / "input"
    tiles_dir_path = tmp_dir_path / "tiles"
    downsampling_dir_path = tmp_dir_path / "downsample"
    tile_index_path = tmp_dir_path / "tile_index.dat"
    semantic_segmentation_dir_path = tmp_dir_path / "semantic_segmentation"
    instance_segmentation_dir_path = tmp_dir_path / "instance_segmentation"

    try:
        if tmp_dir_path.exists():
            shutil.rmtree(tmp_dir_path)

        tmp_input_dir_path.mkdir(exist_ok=True, parents=True)
        tiles_dir_path.mkdir(exist_ok=True, parents=True)
        downsampling_dir_path.mkdir(exist_ok=True, parents=True)
        semantic_segmentation_dir_path.mkdir(exist_ok=True, parents=True)
        instance_segmentation_dir_path.mkdir(exist_ok=True, parents=True)

        file_stem = Path(input_file).stem
        file_name = Path(input_file).name

        point_cloud_path = (tmp_input_dir_path / file_stem).with_suffix(".ply")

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

        tiling_command = [
            "/workspace/venv_tls2trees/bin/python",
            str((Path(rxp_source_dir) / "tile_ply.py").resolve()),
            "-p",
            str(point_cloud_path.resolve()),
            "--odir",
            str(tiles_dir_path.resolve()),
            "--num-prcs",
            str(num_workers),
            "--verbose",
        ]

        downsampling_command = [
            "/workspace/venv_tls2trees/bin/python",
            str((Path(rxp_source_dir) / "downsample.py").resolve()),
            "-i",
            str(tiles_dir_path.resolve()),
            "-o",
            str(downsampling_dir_path.resolve()),
            "--length",
            ".02",
            "--num-prcs",
            str(num_workers),
            "--verbose",
        ]

        semantic_segmentation_commands = []
        instance_segmentation_commands = []

        # ensure that the Python installation from the correct venv is used
        env = os.environ.copy()
        env["PYTHONPATH"] = source_dir

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(tiling_command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False)
            subprocess.run(downsampling_command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False)

            ply_file_paths = [
                str(downsampling_dir_path / file) for file in downsampling_dir_path.iterdir() if file.suffix == ".ply"
            ]

            tile_index_command = [
                "/workspace/venv_tls2trees/bin/python",
                str((Path(rxp_source_dir) / "tile_index.py").resolve()),
                "-i",
                *ply_file_paths,
                "-t",
                str(tile_index_path.resolve()),
                "--num-prcs",
                str(num_workers),
                "--verbose",
            ]

            subprocess.run(tile_index_command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False)

            for file_path in downsampling_dir_path.iterdir():
                if file_path.suffix == ".ply":
                    semantic_segmentation_commands.append(
                        [
                            "/workspace/venv_tls2trees/bin/python",
                            str((Path(source_dir) / "tls2trees/semantic.py").resolve()),
                            "-p",
                            str(file_path.resolve()),
                            "--odir",
                            str(semantic_segmentation_dir_path.resolve()),
                            "--tile-index",
                            str(tile_index_path.resolve()),
                            "--buffer",
                            "5.0",
                            "--num_procs",
                            str(num_workers),
                            "--is-wood",
                            "1.0",
                            "--verbose",
                        ]
                    )

            for semantic_segmentation_command in semantic_segmentation_commands:
                subprocess.run(
                    semantic_segmentation_command,
                    check=True,
                    text=True,
                    cwd=Path(source_dir).resolve(),
                    shell=False,
                    env=env,
                )

            for file_path in semantic_segmentation_dir_path.iterdir():
                if file_path.suffix == ".ply":
                    instance_segmentation_commands.append(
                        [
                            "/workspace/venv_tls2trees/bin/python",
                            "tls2trees/instance.py",
                            "-t",
                            str(file_path.resolve()),
                            "--tindex",
                            str(tile_index_path.resolve()),
                            "--odir",
                            str(instance_segmentation_dir_path.resolve()),
                            "--n-tiles",
                            "5",
                            "--overlap",
                            "5",
                            "--slice-thickness",
                            "0.5",
                            "--find-stems-boundary",
                            "2.0",
                            "2.5",
                            "--find-stems-min-radius",
                            "0.025",
                            "--find-stems-min-points",
                            "200",
                            "--graph-edge-length",
                            "2",
                            "--graph-maximum-cumulative-gap",
                            "3",
                            "--min-points-per-tree",
                            "200",
                            "--add-leaves",
                            "--add-leaves-voxel-length",
                            "0.5",
                            "--add-leaves-edge-length",
                            "1",
                            "--save-diameter-class",
                            "--ignore-missing-tiles",
                            "--pandarallel",
                            "--verbose",
                        ]
                    )

            for instance_segmentation_command in instance_segmentation_commands:
                subprocess.run(
                    instance_segmentation_command,
                    check=True,
                    text=True,
                    cwd=Path(source_dir).resolve(),
                    shell=False,
                    env=env,
                )

        input_point_cloud = read(input_file)

        max_dist = 0.15
        next_instance_id = 1

        tree_point_clouds_list = []
        tree_instance_ids_list = []

        for sub_dir in instance_segmentation_dir_path.iterdir():
            for tree_file_path in sub_dir.iterdir():
                if "leafon" in str(tree_file_path):
                    tree_point_cloud = read(tree_file_path)
                    tree_point_clouds_list.append(tree_point_cloud)
                    tree_instance_ids_list.append(
                        np.full(len(tree_point_cloud), dtype=np.int64, fill_value=next_instance_id)
                    )
                    next_instance_id += 1

        if len(tree_point_clouds_list) > 0:
            tree_point_clouds = pd.concat(tree_point_clouds_list)
            tree_instance_ids = np.concatenate(tree_instance_ids_list)
            kd_tree = KDTree(tree_point_clouds.xyz())  # type: ignore[operator]
            neighbor_distances, neighbor_indices = kd_tree.query(input_point_cloud.xyz() - offset, k=1)
            neighbor_indices = cast(npt.NDArray, neighbor_indices)
            neighbor_distances = cast(npt.NDArray, neighbor_distances)
            distance_mask = neighbor_distances <= max_dist

            instance_ids = np.zeros(len(input_point_cloud), dtype=np.uint32)
            instance_ids[distance_mask] = tree_instance_ids[neighbor_indices[distance_mask]]
        else:
            instance_ids = np.zeros(len(input_point_cloud), dtype=np.int32)

        input_point_cloud["instance_id_prediction"] = instance_ids
        input_point_cloud.to(output_dir_path / file_name)

    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
