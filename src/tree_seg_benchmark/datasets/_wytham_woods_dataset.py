"""Wytham Woods dataset."""

__all__ = ["WythamWoodsDataset"]

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from pointtorch import PointCloud
from pointtorch.io import download_file
from pointtorch.operations.numpy import fit_oriented_bounding_box

from ._dataset import Dataset


class WythamWoodsDataset(Dataset):
    """
    Wytham Woods dataset published in `Calders, Kim, et al. "Laser Scanning Reveals Potential Underestimation of \
    Biomass Carbon in Temperate Forest." Ecological Solutions and Evidence 3.4 (2022): e12197. \
    <https://doi.org/10.1002/2688-8319.12197>`__ A merged and updated version of the dataset was published in
    `Henrich, Jonathan, et al. "TreeLearn: A Deep Learning Method for Segmenting Individual Trees from Ground-Based \
    LiDAR Forest Point Clouds." Ecological Informatics 84 (2024): 102888. \
    <https://doi.org/10.1016/j.ecoinf.2024.102888>`__. This dataset class provides the updated version of the dataset.

    By calling the :code:`prepare` method of the class, the following file structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | │   └── wytham.laz
    | ├── downsampling
    | │   └── wytham_downsampling_<voxel-size>_cm_indices.npy
    | └── metadata
    |     ├── wytham_tree_heights.csv
    |     └── ...

    In the :code:`data` directory, the point cloud files of the dataset are stored. The :code:`downsampling` directory
    is created if :code:`voxel_size` is not :code:`None`. In the directory, numpy files containing the indices of the
    points remaining after the downsampling are stored for each point cloud file. In the :code:`metadata` directory
    several CSV files containing metadata about the dataset (e.g. distribution of tree heights and DBHs) are stored.

    Args:
        data_dir: Path of the directory in which to store the dataset.
        downsampling_voxel_sizes: Voxel sizes for creating a downsampled versions of the dataset using voxel-based
            subsampling. Can be either a single value or a sequence of values. If set to :code:`None`, no downsampled
            versions of the dataset are created. Defaults to :code:`None`.
        drop_unlabeled_points: Whether unlabeled points should be removed from the point clouds. Defaults to
            :code:`False`.
    """

    name = "WythamWoods"

    _file_name = "wytham.laz"
    _file_size = 1436603523
    _file_url = "https://data.goettingen-research-online.de/api/access/datafile/119270?gbrecs=true"

    _files = [
        {
            "ID": "wytham",
            "Size": 593553644,
            "Subset": "test",
            "Platform": "TLS",
            "Country": "United Kingdom",
            "Sensor": "RIEGL VZ-400",
            "Season": "leaf-off",
            "AcquisitionDate": "November 2015 - January 2016",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "",
            "Understorey": "moderate",
        }
    ]

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
    ):
        super().__init__(
            data_dir,
            instance_id_column="treeID",
            invalid_instance_id=0,
            classification_column="classification",
            columns_to_drop=["red", "green", "blue"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

    def _download(self):
        if self.exists():
            return

        file_path = self._tmp_dir / WythamWoodsDataset._file_name

        if not file_path.exists() or WythamWoodsDataset._file_size != os.path.getsize(file_path):
            download_file(
                WythamWoodsDataset._file_url,
                file_path,
                progress_bar_desc=f"Download {WythamWoodsDataset.name} dataset...",
            )

    def _initial_preprocessing_steps(  # pylint: disable=unused-argument]
        self, point_cloud: PointCloud, file_id: str
    ) -> PointCloud:
        """
        Removes unlabeled points that are not within the convex hull of the set of labeled points.

        Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID / name of the point cloud to preprocess.
        """

        xyz = point_cloud.xyz()

        is_labeled_mask = point_cloud["classification"] != 3

        bounding_box, transformation_matrix, _ = fit_oriented_bounding_box(xyz[is_labeled_mask], dim=2)

        transformed_xyz = np.matmul(transformation_matrix, (xyz).T).T

        buffer_width_min = np.array([10.0, 10.0], dtype=np.float64)
        buffer_width_max = np.array([10.0, 25.0], dtype=np.float64)

        keep_mask = np.logical_and(
            transformed_xyz[:, :2] >= bounding_box.min + buffer_width_min,
            transformed_xyz[:, :2] <= bounding_box.max - buffer_width_max,
        ).all(axis=-1)

        point_cloud = point_cloud[keep_mask].copy()

        return point_cloud

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        return [(file["ID"], (self._tmp_dir / file["ID"]).with_suffix(".laz")) for file in WythamWoodsDataset._files]

    def terrain_class_id(self):
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return 2

    def trunk_class_id(self):
        """
        ID of the trunk class in the semantic segmentation labels of the dataset.
        """
        return 4
