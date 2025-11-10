"""Wytham Woods dataset."""

__all__ = ["WythamWoodsDataset"]

import os
from pathlib import Path
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from pointtorch import PointCloud
from pointtorch.io import download_file, unzip
from pointtorch.operations.numpy import fit_oriented_bounding_box

from ._dataset import Dataset, FileInfo


class WythamWoodsDataset(Dataset):
    """
    Wytham Woods dataset published in `Calders, Kim, et al. "Laser Scanning Reveals Potential Underestimation of \
    Biomass Carbon in Temperate Forest." Ecological Solutions and Evidence 3.4 (2022): e12197. \
    <https://doi.org/10.1002/2688-8319.12197>`__ 
    
    This class provides two different versions of this dataset:

    - :code:`"tree_learn"`: This version is a merged and updated version of the dataset that was published in
      `Henrich, Jonathan, et al. "TreeLearn: A Deep Learning Method for Segmenting Individual Trees from \
      Ground-Based LiDAR Forest Point Clouds." Ecological Informatics 84 (2024): 102888. \
      <https://doi.org/10.1016/j.ecoinf.2024.102888>`__. This dataset version includes unlabeled parts at the point
      cloud borders, which are removed by clipping an oriented bounding box around the labeled points, as described in
      `Burmeister, Josafat-Mattias, et al. "treeX: Unsupervised Tree Instance Segmentation in Dense Forest Point \
      Clouds." arXiv preprint arXiv:2509.03633 (2025) <https://arxiv.org/abs/2509.03633>`__.
    - :code:`"benchmark"`: This version is the one published in `Cherlet, Wout, et al. (2025) "Benchmarking Tree \
      Instance Segmentation of Terrestrial Laser Scanning Point Clouds." [in review] \
      <https://zenodo.org/records/16875688>`__. It divides the dataset into training, validation, and test sets.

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
        version: Dataset version: :code:`"tree_learn"` | :code:`"benchmarking"`.
        subset: Subset of the dataset to download. If set to :code:`None`, the entire dataset is downloaded. When using
            the :code:`"tree_learn"` version of the dataset, :code:`"subset"` must be set to :code:`None` since this
            dataset version does not define a data split.
        downsampling_voxel_sizes: Voxel sizes for creating a downsampled versions of the dataset using voxel-based
            subsampling. Can be either a single value or a sequence of values. If set to :code:`None`, no downsampled
            versions of the dataset are created. Defaults to :code:`None`.
        drop_unlabeled_points: Whether unlabeled points should be removed from the point clouds. Defaults to
            :code:`False`.
    """

    name = "WythamWoods"

    _files_to_download = {
        "tree_learn": {
            "name": "wytham.laz",
            "size": 1436603523,
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119270?gbrecs=true",
        },
        "benchmarking": {
            "name": "wytham_benchmarking.zip",
            "size": 2997813248,
            "url": "https://zenodo.org/records/16875688/files/wytham.zip?download=1",
        },
    }

    _files = {
        "wytham": {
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
            "CrownClosureRemark": "closed",
            "Understorey": "moderate",
        },
        "wytham_train": {
            "Subset": "train",
            "Platform": "TLS",
            "Country": "United Kingdom",
            "Sensor": "RIEGL VZ-400",
            "Season": "leaf-off",
            "AcquisitionDate": "November 2015 - January 2016",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "moderate",
        },
        "wytham_val": {
            "Subset": "val",
            "Platform": "TLS",
            "Country": "United Kingdom",
            "Sensor": "RIEGL VZ-400",
            "Season": "leaf-off",
            "AcquisitionDate": "November 2015 - January 2016",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "moderate",
        },
        "wytham_test": {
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
            "CrownClosureRemark": "closed",
            "Understorey": "moderate",
        },
    }

    def __init__(
        self,
        data_dir: Union[str, Path],
        version: Literal["tree_learn", "benchmarking"] = "benchmarking",
        subset: Optional[Literal["train", "val", "test"]] = "test",
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
    ):
        if version not in ["tree_learn", "benchmarking"]:
            raise ValueError(f"Invalid dataset version: {version}")

        super().__init__(
            data_dir,
            subset=subset,
            instance_id_column="treeID" if version == "tree_learn" else "instance",
            invalid_instance_id=0 if version == "tree_learn" else -1,
            classification_column="classification" if version == "tree_learn" else "semantic",
            columns_to_drop=["red", "green", "blue"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

        if version == "tree_learn" and subset is not None:
            raise ValueError(
                f"Subset must be None when the 'tree_learn' version of the {WythamWoodsDataset.name} dataset is used."
            )

        self._version = version

    def _file_infos(self) -> Dict[str, FileInfo]:
        """
        Returns:
            Dictionary containing the IDs (keys) and file infos (values) of the files in the datasets.
        """
        file_infos = self.__class__._files  # pylint: disable=protected-access
        if self._version == "tree_learn":
            filtered_file_infos = {key: val for key, val in file_infos.items() if key == "wytham"}
        else:
            filtered_file_infos = {key: val for key, val in file_infos.items() if key != "wytham"}

        return filtered_file_infos

    def _download(self):
        if self.exists():
            return

        file_path = self._tmp_dir / WythamWoodsDataset._files_to_download[self._version]["name"]
        file_url = WythamWoodsDataset._files_to_download[self._version]["url"]
        expected_file_size = WythamWoodsDataset._files_to_download[self._version]["size"]

        if not file_path.exists() or expected_file_size != os.path.getsize(file_path):
            download_file(
                file_url,
                file_path,
                progress_bar_desc=f"Download {WythamWoodsDataset.name} dataset ({self._version} version)...",
            )
        if self._version == "benchmarking":
            files_to_unzip = []
            for file_id in WythamWoodsDataset._files:
                if file_id == "wytham":
                    continue
                if not (self._tmp_dir / file_id).with_suffix(".ply").exists():
                    files_to_unzip.append(f"{file_id}.ply")

            if len(files_to_unzip) > 0:
                unzip(
                    file_path,
                    self._tmp_dir,
                    items=files_to_unzip,
                    progress_bar_desc=f"Unzip {WythamWoodsDataset.name} dataset",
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

        if self._version == "tree_learn":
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

        suffix = ".laz" if self._version == "tree_learn" else ".ply"

        unprocessed_file_paths = []
        for file_id, file_info in self._file_infos().items():
            if self._subset is None or file_info["Subset"] == self._subset:
                unprocessed_file_paths.append((file_id, (self._tmp_dir / file_id).with_suffix(suffix)))

        return unprocessed_file_paths

    def invalid_class_ids(self) -> List[int]:
        """
        IDs of classes that should be discarded or marked as unlabeled during preprocessing.
        """
        if self._version == "tree_learn":
            return [3]
        return []

    def terrain_class_id(self) -> Optional[int]:
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """

        return None

    def trunk_class_id(self) -> Optional[int]:
        """
        ID of the trunk class in the semantic segmentation labels of the dataset.
        """

        return None
