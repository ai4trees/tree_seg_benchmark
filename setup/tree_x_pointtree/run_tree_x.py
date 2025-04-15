""" Script to execute the treeX implementation from pointtree for a given point cloud file. """

from pathlib import Path

import fire
from pointtree.instance_segmentation import TreeXAlgorithm
from pointtorch import read


def tree_x(input_file: str, output_dir: str):
    """ Script to execute the treeX implementation from pointtree for a given point cloud file. """
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(exist_ok=True, parents=True)

    file_stem = Path(input_file).stem

    algorithm = TreeXAlgorithm()
    point_cloud = read(input_file)
    instance_ids, _, _ = algorithm(point_cloud.xyz())
    point_cloud["instance_id_prediction"] = instance_ids
    point_cloud.to(output_dir_path / f"{file_stem}.laz")


if __name__ == "__main__":
    fire.Fire(tree_x)
