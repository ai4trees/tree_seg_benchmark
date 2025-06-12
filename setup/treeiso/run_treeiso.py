"""Script to execute treeiso for a given point cloud file."""

import os
from pathlib import Path
from typing import Optional

import fire
import numpy as np
from pointtorch import read
from pointtorch.operations.numpy import voxel_downsampling, make_labels_consecutive
from pointtree.operations import cloth_simulation_filtering, statistical_outlier_removal
from treeiso import process_las_file  # type: ignore [import-not-found] # pylint: disable=no-name-in-module


def tree_iso(  # pylint: disable=too-many-locals
    input_file: str,
    output_dir: str,
    *,
    voxel_size: Optional[float] = 0.02,
    outlier_removal_k: int = 10,
    outlier_removal_std_multiplier: float = 1.0,
    csf_terrain_classification_threshold: float = 0.5,
    csf_correct_steep_slope: bool = False,
    csf_iterations: int = 500,
    csf_resolution: float = 0.5,
    csf_rigidness: int = 2,
):
    """
    Script to execute the Python implementation (accelerated by C++) of treeiso for a given point cloud file. Before
    processing the point cloud with treeiso, noise is removed using a statistical outlier removal approach, the point
    clouds are downsampled using voxel-based downsampling, and terrain points are removed from the point cloud using the
    Cloth Simulation Filtering (CSF) algorithm proposed in `Zhang, Wuming, et al. "An Easy-to-Use Airborne LiDAR Data \
    Filtering Method Based on Cloth Simulation." Remote Sensing 8.6 (2016): 501 <https://doi.org/10.3390/rs8060501>`__.

    Args:
        input_file: Path of the point cloud file to process.
        output_dir: Path of the directory in which to store the processing results.
        voxel_size: Voxel size used to downsample the point clouds before processing them with treeiso. If set to
            :code:`None`, no downsampling is done. Defaults to :code:`None`.
        outlier_removal_k: Number of neighboring points to consider in statistical outlier removal. Defaults to
            :code:`10`.
        outlier_removal_std_multiplier: Multiplier for the standard deviation in the calculation of the distance
            threshold in statistical outlier removal. Defaults to :code:`1.0`
        csf_terrain_classification_threshold: Maximum height above the cloth a point can have in the CSF algorithm in
            order to be classified as terrain point (in meters). All points whose distance to the cloth is equal or
            below this threshold are classified as terrain points.
        csf_correct_steep_slope: Whether to include a post-processing step in the CSF algorithm that handles steep
            slopes.
        csf_iterations: Maximum number of iterations of the CSF algorithm.
        csf_resolution: Resolution of the cloth grid in the CSF algorithm (in meters).
        csf_rigidness: Rigidness of the cloth in the CSF algorithm (the three levels :code:`1`, :code:`2`, and :code:`3`
            are available, where :code:`1` is the lowest and :code:`3` the highest rigidness).
    """

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(exist_ok=True, parents=True)

    file_stem = Path(input_file).stem
    point_cloud = read(input_file)

    xyz, selected_indices = statistical_outlier_removal(
        point_cloud.xyz(), k=outlier_removal_k, std_multiplier=outlier_removal_std_multiplier
    )

    if voxel_size is not None:
        downsampled_xyz, downsampled_indices, inverse_indices = voxel_downsampling(xyz, voxel_size=voxel_size)
    else:
        downsampled_xyz = xyz

    terrain_classification = cloth_simulation_filtering(
        downsampled_xyz,
        classification_threshold=csf_terrain_classification_threshold,
        correct_steep_slope=csf_correct_steep_slope,
        iterations=csf_iterations,
        resolution=csf_resolution,
        rigidness=csf_rigidness,
    )

    if voxel_size is not None:
        non_terrain_indices = downsampled_indices[terrain_classification == 1]
    else:
        non_terrain_indices = np.flatnonzero(terrain_classification == 1)

    preprocessed_point_cloud_path = output_dir_path / f"{file_stem}_preprocessed.laz"

    preprocessed_point_cloud = point_cloud.iloc[selected_indices[non_terrain_indices]].copy()
    preprocessed_point_cloud.to(preprocessed_point_cloud_path)

    process_las_file(str(preprocessed_point_cloud_path))

    result_point_cloud_path = output_dir_path / f"{file_stem}_preprocessed_treeiso.laz"

    result = read(result_point_cloud_path)

    instance_ids = np.full(len(point_cloud), fill_value=0, dtype=np.uint32)

    if voxel_size is not None:
        instance_ids_downsampled = np.full(len(downsampled_xyz), fill_value=0, dtype=np.uint32)
        instance_ids_downsampled[terrain_classification == 1] = make_labels_consecutive(
            result["final_segs"].to_numpy(), start_id=1
        )
        instance_ids[selected_indices] = instance_ids_downsampled[inverse_indices] + 1
    else:
        instance_ids[selected_indices[terrain_classification == 1]] = make_labels_consecutive(
            result["final_segs"].to_numpy(), start_id=1
        )

    os.remove(preprocessed_point_cloud_path)
    os.remove(result_point_cloud_path)

    point_cloud["instance_id_prediction"] = instance_ids
    point_cloud.to(output_dir_path / f"{file_stem}_treeiso.laz")


if __name__ == "__main__":
    fire.Fire(tree_iso)
