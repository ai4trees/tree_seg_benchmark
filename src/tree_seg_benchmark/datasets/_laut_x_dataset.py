"""LAUTx dataset."""

__all__ = ["LautXDataset"]

import os
from pathlib import Path
from typing import List, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
import pandas as pd
from pointtorch import PointCloud, read
from pointtorch.io import download_file
from scipy.spatial import KDTree

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class LautXDataset(Dataset):
    """
    LAUTx dataset published in `Tockner, Andreas, et al. "LAUTx - Individual Tree Point Clouds from Austrian Forest \
    Inventory Plots." (2022). <10.5281/zenodo.3698956>`__. A merged and updated version of the dataset was published in
    `Henrich, Jonathan, et al. "TreeLearn: A Deep Learning Method for Segmenting Individual Trees from Ground-Based \
    LiDAR Forest Point Clouds." Ecological Informatics 84 (2024): 102888. \
    <https://doi.org/10.1016/j.ecoinf.2024.102888>`__. This dataset class provides the updated version of the dataset.

    By calling the :code:`prepare` method of the class, the following file structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | │   ├── p1.laz
    | │   └── ...
    | ├── downsampling
    | │   ├── p1_downsampling_<voxel-size>_cm_indices.npy
    | │   └── ...
    | └── metadata
    |     ├── p1_tree_heights.csv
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

    name = "LAUTx"

    # ToDo: Officially publish the raw files?  # pylint: disable=fixme
    _raw_files: List[DownloadFileInfo] = [
        {
            "name": "p1.laz",
            "url": "https://bokubox.boku.ac.at/get/4ab20556a97f37dc6859325ebaf8fe60/1.laz",
            "size": 580397519,
        },
        {
            "name": "p2.laz",
            "url": "https://bokubox.boku.ac.at/get/0c903483892d8d705c4050adb33e7fc2/2.laz",
            "size": 405148468,
        },
        {
            "name": "p4.laz",
            "url": "https://bokubox.boku.ac.at/get/90f4b247d453d59e53d0406736bb10c6/4.laz",
            "size": 847361538,
        },
        {
            "name": "p10.laz",
            "url": "https://bokubox.boku.ac.at/get/ed8a8b857fa77226105dd1df48201b67/10.laz",
            "size": 460233472,
        },
        {
            "name": "p12.laz",
            "url": "https://bokubox.boku.ac.at/get/16b4dc66f275acf09d46f8eaec0bbf01/12.laz",
            "size": 498608927,
        },
        {
            "name": "p14.laz",
            "url": "https://bokubox.boku.ac.at/get/fd35fd7e64aada19416e321d520eb284/14.laz",
            "size": 338185867,
        },
    ]

    _tree_learn_files: List[DownloadFileInfo] = [
        {
            "name": "p1.laz",
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119258?gbrecs=true",
            "size": 378085897,
        },
        {
            "name": "p2.laz",
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119262?gbrecs=true",
            "size": 249878613,
        },
        {
            "name": "p4.laz",
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119263?gbrecs=true",
            "size": 535338082,
        },
        {
            "name": "p10.laz",
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119259?gbrecs=true",
            "size": 283169405,
        },
        {
            "name": "p12.laz",
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119260?gbrecs=true",
            "size": 318511020,
        },
        {
            "name": "p14.laz",
            "url": "https://data.goettingen-research-online.de/api/access/datafile/119261?gbrecs=true",
            "size": 203429504,
        },
    ]

    _tree_inventory_data = {
        "name": "segmented_trees.csv",
        "url": "https://zenodo.org/records/6560112/files/segmented_trees.csv?download=1",
        "size": 137568,
    }

    _files = [
        {
            "ID": "p1",
            "Size": 606467062,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "March 2019",
            "StandType": "deciduous-dominated",
            "DevelopmentStage": "mature stand",
            "Stratification": "multi-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "sparse",
        },
        {
            "ID": "p2",
            "Size": 420726108,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "March 2019",
            "StandType": "deciduous-dominated",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "",
            "Understorey": "sparse",
        },
        {
            "ID": "p4",
            "Size": 878703168,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "March 2019",
            "StandType": "coniferous",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "moderate",
        },
        {
            "ID": "p10",
            "Size": 469377440,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "March 2019",
            "StandType": "deciduous-dominated",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "",
            "Understorey": "dense",
        },
        {
            "ID": "p12",
            "Size": 520734999,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "March 2019",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "dense",
        },
        {
            "ID": "p14",
            "Size": 344775180,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "March 2019",
            "StandType": "mixed",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "",
            "Understorey": "sparse",
        },
    ]

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
    ):
        super().__init__(
            data_dir,
            instance_id_column="instance_id",
            invalid_instance_id=0,
            classification_column="classification",
            columns_to_drop=["red", "green", "blue"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

    def _download(self):
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """
        if self.exists():
            return

        tree_inventory_file_path = self._tmp_dir / LautXDataset._tree_inventory_data["name"]

        if (
            not tree_inventory_file_path.exists()
            or os.path.getsize(tree_inventory_file_path) != LautXDataset._tree_inventory_data["size"]
        ):
            download_file(
                LautXDataset._tree_inventory_data["url"],
                tree_inventory_file_path,
                progress_bar_desc=f"Dowload {LautXDataset.name}, {LautXDataset._tree_inventory_data['name']}",
            )

        for file in LautXDataset._tree_learn_files:
            file_path = self._tmp_dir / file["name"].replace(".laz", "_tree_learn.laz")

            if file_path.exists() and os.path.getsize(file_path) == file["size"]:
                continue

            download_file(
                file["url"], file_path, progress_bar_desc=f"Dowload {LautXDataset.name}, {file['name']} (labeled)..."
            )

        for file in LautXDataset._raw_files:
            file_path = self._tmp_dir / file["name"]

            if file_path.exists() and os.path.getsize(file_path) == file["size"]:
                continue

            download_file(
                file["url"], file_path, progress_bar_desc=f"Dowload {LautXDataset.name}, {file['name']} (original)..."
            )

    def _initial_preprocessing_steps(self, point_cloud: PointCloud, file_id: str) -> PointCloud:
        """
        This method implements a preprocessing step that maps the labels from labeled point clouds published by
        Henrich et al. to the original point cloud files. This step is necessary because the point cloud files
        published by Henrich et al. do not contain intensity values.

        Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID / name of the point cloud to preprocess.
        """

        max_coords_raw = point_cloud.xyz().max(axis=0)

        tree_learn_point_cloud = read(self._tmp_dir / f"{file_id}_tree_learn.laz")

        max_coords_tree_learn = tree_learn_point_cloud.xyz().max(axis=0)

        shift = max_coords_raw - max_coords_tree_learn

        tree_learn_point_cloud[["x", "y", "z"]] = tree_learn_point_cloud.xyz() + shift

        kd_tree = KDTree(tree_learn_point_cloud.xyz())

        neighbor_dists, neighbor_indices = kd_tree.query(point_cloud.xyz(), k=1, workers=-1)

        assert (neighbor_dists <= 0.005).all()  # type: ignore[union-attr]

        point_cloud["instance_id"] = tree_learn_point_cloud["treeID"].to_numpy()[neighbor_indices]
        point_cloud["classification"] = tree_learn_point_cloud["classification"].to_numpy()[neighbor_indices]

        return point_cloud

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file, raw_file in zip(LautXDataset._files, LautXDataset._raw_files):
            unprocessed_file_paths.append((file["ID"], self._tmp_dir / raw_file["name"]))

        return unprocessed_file_paths

    def _get_tree_heights(self, point_cloud, file_id):
        """
        Retrieves tree heights from the measurement files included in the dataset.

        Args:
            point_cloud: Point cloud for which to retrieve the tree heights.
            file_id: ID / name of the point cloud file.

        Returns:
            List of tree heights.
        """

        tree_heights_computed = super()._get_tree_heights(point_cloud, file_id)

        file_path = self._tmp_dir / "segmented_trees.csv"

        measurements = pd.read_csv(file_path, sep=";", decimal=",")

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        tree_heights = []
        for instance_id in unique_instance_ids:
            original_instance_id = self._instance_id_mapping[file_id][instance_id]
            instance_mask = np.logical_and(measurements["plot"] == file_id, measurements["id"] == original_instance_id)
            measurement = measurements.loc[instance_mask, "height"]
            assert len(measurement) == 1

            tree_height = measurement.iloc[0]

            if not np.isfinite(tree_height):
                tree_height = [x["Height [m]"] for x in tree_heights_computed if x["TreeID"] == instance_id][0]

            tree_heights.append({"TreeID": instance_id, "Height [m]": tree_height})

        return tree_heights

    def _get_dbhs(self, point_cloud, file_id):
        """
        Retrieves DBH values from the measurement files included in the dataset.

        Args:
            point_cloud: Point cloud for which to retrieve the DBH values.
            file_id: ID / name of the point cloud file.

        Returns:
            List of DBH values.
        """

        file_path = self._tmp_dir / "segmented_trees.csv"

        measurements = pd.read_csv(file_path, sep=";", decimal=",")

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        dbhs = []
        for instance_id in unique_instance_ids:
            original_instance_id = self._instance_id_mapping[file_id][instance_id]
            instance_mask = np.logical_and(measurements["plot"] == file_id, measurements["id"] == original_instance_id)
            measurement = measurements.loc[instance_mask, "dbh"]
            assert len(measurement) == 1
            dbhs.append({"TreeID": instance_id, "DBH [m]": measurement.iloc[0] / 100})

        return dbhs

    def invalid_class_ids(self) -> List[int]:
        """
        IDs of classes that should be discarded during preprocessing.
        """
        return [3]

    def terrain_class_id(self):
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return 2
