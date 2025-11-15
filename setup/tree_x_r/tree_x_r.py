"""Script to process point cloud files with R implementation of TreeX."""

import contextlib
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
    source_dir: str = "/workspace/treeX",
    performance_metrics_file: Optional[str] = None,
) -> None:
    """
    Script to process point cloud files with R implementation of TreeX.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        source_dir: Path of the directory containing the TreeX source code. Defaults to :code:`./treeX`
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

        r_profile_path = Path.home() / ".Rprofile"
        r_profile_path.parent.mkdir(exist_ok=True, parents=True)

        modify_r_profile = True
        if r_profile_path.exists():
            with open(r_profile_path, "r", encoding="utf-8") as f:
                r_profile = f.read()
                if "options(bitmapType='cairo')" in r_profile:
                    modify_r_profile = False

        if modify_r_profile:
            with open(r_profile_path, "a", encoding="utf-8") as f:
                f.write("options(bitmapType='cairo')\n")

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

        config_path = Path(__file__).parent / "config.R"
        config_target_path = tmp_dir_path / "config.R"
        shutil.copyfile(config_path, config_target_path)

        command = [
            "Rscript",
            "WORKFLOW_treeX_cmd.R",
            str(point_cloud_path.resolve()),
            str(config_target_path.resolve()),
            str(tmp_dir_path.resolve()),
        ]

        #ToDo: remap intensities

        profiler: ContextManager
        if "linux" in sys.platform and performance_metrics_file is not None:
            profiler = SubprocessProfiler(performance_metrics_file)
        else:
            profiler = contextlib.suppress()

        with profiler:
            subprocess.run(command, check=True, text=True, cwd=Path(source_dir).resolve(), shell=False)

        with open(config_path, "r", encoding="utf-8") as f:
            config = f.read()
        search_result = re.search(r"exportSlice.lowerLimit\s*=\s*(\d+[.\d]*)\s", config)
        lower_limit = float(search_result.group(1)) * 100 if search_result is not None else 100

        search_result = re.search(r"exportSlice.upperLimit\s*=\s*(\d+[.\d]*)\s", config)
        upper_limit = float(search_result.group(1)) * 100 if search_result is not None else 300

        search_result = re.search(r"limitShare\s*=\s*(\d+[.\d]*)\s", config)
        limit_share = float(search_result.group(1)) if search_result is not None else 0.002

        search_result = re.search(r"zScale\s*=\s*(\d+)\s", config)
        z_scale = int(search_result.group(1)) if search_result is not None else 2

        search_result = re.search(r"voxelSize\s*=\s*(\d+)\s", config)
        voxel_size = int(search_result.group(1)) if search_result is not None else 5

        input_point_cloud = read(input_file)
        crowns_output_path = (
            tmp_dir_path
            / f"{file_stem}.laz_ALLGO_{int(lower_limit)}to{int(upper_limit)}_dbh"
            / f"crowns_lim{limit_share}_Z{z_scale}_vox{voxel_size}"
            / f"{file_stem}.laz_crowns.laz"
        )
        blanks_output_path = (
            tmp_dir_path
            / f"{file_stem}.laz_ALLGO_{int(lower_limit)}to{int(upper_limit)}_dbh"
            / f"crowns_lim{limit_share}_Z{z_scale}_vox{voxel_size}"
            / f"{file_stem}.laz_blanks.laz"
        )

        if crowns_output_path.exists():
            tree_point_cloud = read(crowns_output_path)
            tree_point_cloud[["x", "y", "z"]] = tree_point_cloud.xyz() + offset
            non_tree_point_cloud = read(blanks_output_path)
            non_tree_point_cloud[["x", "y", "z"]] = non_tree_point_cloud.xyz() + offset

            instance_ids = np.zeros(len(tree_point_cloud) + len(non_tree_point_cloud), dtype=np.uint32)

            instance_ids[: len(tree_point_cloud)] = make_labels_consecutive(
                tree_point_cloud["StemID"].to_numpy(), start_id=1
            )
            instance_ids[len(tree_point_cloud) :] = 0

            # to map the tree IDs of the merged predicted point cloud to the original point cloud, both point clouds are
            # sorted by the xyz coordinates, the instance IDs are mapped and the sorting is reversed afterwards
            sorting_indices_predicted = np.lexsort(
                (
                    np.concatenate((tree_point_cloud["x"], non_tree_point_cloud["x"])),
                    np.concatenate((tree_point_cloud["y"], non_tree_point_cloud["y"])),
                    np.concatenate((tree_point_cloud["z"], non_tree_point_cloud["z"])),
                )
            )
            sorting_indices_original = np.lexsort(
                (input_point_cloud["x"], input_point_cloud["y"], input_point_cloud["z"])
            )

            input_point_cloud["instance_id_prediction"] = instance_ids[sorting_indices_predicted][
                np.argsort(sorting_indices_original)
            ]
        else:
            input_point_cloud["instance_id_prediction"] = np.zeros(len(input_point_cloud), dtype=np.uint32)

        input_point_cloud.to((output_dir_path / file_name).with_suffix(".laz"))
    finally:
        shutil.rmtree(tmp_dir_path)


if __name__ == "__main__":
    fire.Fire(segment_point_cloud)
