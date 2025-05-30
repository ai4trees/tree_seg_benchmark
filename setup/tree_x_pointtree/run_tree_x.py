"""Script to execute the treeX implementation from pointtree for a given point cloud file."""

from pathlib import Path
from typing import Optional

import fire
from pointtree.instance_segmentation import TreeXAlgorithm
from pointtree.instance_segmentation.tree_x_presets import TreeXPresetOriginal, TreeXPresetTLS, TreeXPresetULS
from pointtorch import read
import yaml


def tree_x(input_file: str, output_dir: str, config_file: Optional[str] = None, preset: Optional[str] = None):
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

    if config_file is not None:
        with open(config_file, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
        for key, value in config.items():
            kwargs[key] = value

    algorithm = TreeXAlgorithm(**kwargs)
    point_cloud = read(input_file)
    instance_ids, _, _ = algorithm(point_cloud.xyz())
    point_cloud["instance_id_prediction"] = instance_ids
    point_cloud.to(output_dir_path / f"{file_stem}.laz")


if __name__ == "__main__":
    fire.Fire(tree_x)
