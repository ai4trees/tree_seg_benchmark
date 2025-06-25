"""Script to execute the treeX implementation from pointtree for a given point cloud file."""

from pathlib import Path
from typing import Optional

import fire
import numpy as np
import numpy.typing as npt
from pointtree.instance_segmentation import TreeXAlgorithm
from pointtree.instance_segmentation.tree_x_presets import TreeXPresetOriginal, TreeXPresetTLS, TreeXPresetULS
from pointtorch import read
import yaml


def tree_x(  # pylint: disable=too-many-locals
    input_file: str,
    output_dir: str,
    config: Optional[str] = None,
    preset: Optional[str] = None,
    visualization_folder: Optional[str] = None,
):
    """Script to execute the treeX implementation from pointtree for a given point cloud file."""
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(exist_ok=True, parents=True)

    file_stem = Path(input_file).stem

    kwargs = {}

    if preset == "Original":
        kwargs = dict(TreeXPresetOriginal())
    if preset == "TLS":
        kwargs = dict(TreeXPresetTLS())
    if preset == "ULS":
        kwargs = dict(TreeXPresetULS())

    if config is not None:
        with open(config, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        for key, value in config_dict.items():
            kwargs[key] = value
    kwargs["invalid_tree_id"] = 0
    if visualization_folder is not None:
        kwargs["visualization_folder"] = visualization_folder

    algorithm = TreeXAlgorithm(**kwargs)
    point_cloud = read(input_file)

    intensities: Optional[npt.NDArray] = None
    if "intensity" in point_cloud.columns:
        intensities = point_cloud["intensity"].to_numpy().astype(np.uint16)
        # some point clouds contain intensity values with a maximum of 255 instead of 65535 (as used in the las
        # specification)
        if intensities.max() <= 255:
            intensities = intensities / 255 * 65535

    instance_ids, _, _ = algorithm(point_cloud.xyz(), intensities=intensities, point_cloud_id=file_stem)
    point_cloud["instance_id_prediction"] = instance_ids
    point_cloud.to(output_dir_path / f"{file_stem}.laz")

    performance_metrics = algorithm.performance_metrics()
    performance_metrics.to_csv(output_dir_path / f"{file_stem}_detailed_performance_metrics.csv", index=False)


if __name__ == "__main__":
    fire.Fire(tree_x)
