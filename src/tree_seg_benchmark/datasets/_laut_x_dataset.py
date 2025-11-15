"""LAUTx dataset."""

__all__ = ["LautXDataset"]

import os
from pathlib import Path
import shutil
from typing import List, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
import pandas as pd
from pointtorch.io import download_file, unzip

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class LautXDataset(Dataset):
    """
    LAUTx dataset published in `Tockner, Andreas, et al. "LAUTx - Individual Tree Point Clouds from Austrian Forest \
    Inventory Plots." (2022). <10.5281/zenodo.3698956>`__. A merged and updated version of the dataset was published in
    `Henrich, Jonathan, et al. "TreeLearn: A Deep Learning Method for Segmenting Individual Trees from Ground-Based \
    LiDAR Forest Point Clouds." Ecological Informatics 84 (2024): 102888. \
    <https://doi.org/10.1016/j.ecoinf.2024.102888>`__. In `Burmeister, Josafat-Mattias, et al. "treeX: Unsupervised \
    Tree Instance Segmentation in Dense Forest Point Clouds." arXiv preprint arXiv:2509.03633 (2025). \
    <https://doi.org/10.48550/arXiv.2509.03633>`__, the intensity values from the original dataset were added to the
    updated dataset version created by Henrich et al. This dataset class provides the latter version of the dataset.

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

    _zip_file: DownloadFileInfo = {
        "name": "PLS_manual_segmentation_complete_point_clouds.zip",
        "url": "https://zenodo.org/records/16910335/files/PLS_manual_segmentation_complete_point_clouds.zip?download=1",
        "size": 3491124156,
    }

    _tree_inventory_data = {
        "name": "segmented_trees.csv",
        "url": "https://zenodo.org/records/6560112/files/segmented_trees.csv?download=1",
        "size": 137568,
    }

    _files = {
        "p1": {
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
        "p2": {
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
            "CrownClosureRemark": "closed",
            "Understorey": "sparse",
        },
        "p4": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "moderate",
        },
        "p10": {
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
            "CrownClosureRemark": "with openings",
            "Understorey": "dense",
        },
        "p12": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "dense",
        },
        "p14": {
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
            "CrownClosureRemark": "closed",
            "Understorey": "sparse",
        },
    }

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
    ):
        super().__init__(
            data_dir,
            instance_id_column="treeIDv2",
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

        zip_file = LautXDataset._zip_file
        file_path = self._tmp_dir / zip_file["name"]

        if not file_path.exists() or os.path.getsize(file_path) != zip_file["size"]:

            download_file(
                zip_file["url"], file_path, progress_bar_desc=f"Dowload {LautXDataset.name}, {zip_file['name']}..."
            )

        files_to_unzip = []
        file_ids_to_unzip = []
        for file_id in LautXDataset._files:
            if not (self._tmp_dir / file_id).with_suffix(".laz").exists():
                file_ids_to_unzip.append(file_id)
                files_to_unzip.append(f"PLS_manual_segmentation_complete_point_clouds/{file_id}.laz")

        if len(files_to_unzip) > 0:
            unzip(
                file_path,
                self._tmp_dir,
                items=files_to_unzip,
                progress_bar_desc=f"Unzip {LautXDataset.name} dataset",
            )
            for file_id in file_ids_to_unzip:
                shutil.move(
                    self._tmp_dir / "PLS_manual_segmentation_complete_point_clouds" / f"{file_id}.laz",
                    self._tmp_dir / f"{file_id}.laz",
                )
            shutil.rmtree(self._tmp_dir / "PLS_manual_segmentation_complete_point_clouds")

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file_id in LautXDataset._files:
            unprocessed_file_paths.append((file_id, self._tmp_dir / f"{file_id}.laz"))

        return unprocessed_file_paths

    def _get_tree_heights(self, point_cloud, file_id):  # pylint: disable=too-many-locals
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

        original_instance_ids = point_cloud["treeIDv1"].to_numpy()

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        tree_heights = []
        for instance_id in unique_instance_ids:
            point_cloud_instance_mask = point_cloud["instance_id"] == instance_id

            original_ids_of_current_tree, counts = np.unique(
                original_instance_ids[point_cloud_instance_mask], return_counts=True
            )
            mask = original_ids_of_current_tree != 0
            original_ids_of_current_tree = original_ids_of_current_tree[mask]
            counts = counts[mask]
            assert counts[np.argmax(counts)] / point_cloud_instance_mask.sum() > 0.8
            original_instance_id = original_ids_of_current_tree[np.argmax(counts)]

            instance_mask = np.logical_and(measurements["plot"] == file_id, measurements["id"] == original_instance_id)
            measurement = measurements.loc[instance_mask, "height"]
            assert len(measurement) == 1

            tree_height = measurement.iloc[0]

            if not np.isfinite(tree_height):
                tree_height = [x["Height [m]"] for x in tree_heights_computed if x["TreeID"] == instance_id][0]

            tree_heights.append({"TreeID": instance_id, "Height [m]": tree_height})

        return tree_heights

    def _get_dbhs(self, point_cloud, file_id):  # pylint: disable=too-many-locals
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

        original_instance_ids = point_cloud["treeIDv1"].to_numpy()

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        dbhs = []
        for instance_id in unique_instance_ids:
            point_cloud_instance_mask = point_cloud["instance_id"] == instance_id

            original_ids_of_current_tree, counts = np.unique(
                original_instance_ids[point_cloud_instance_mask], return_counts=True
            )
            mask = original_ids_of_current_tree != 0
            original_ids_of_current_tree = original_ids_of_current_tree[mask]
            counts = counts[mask]
            assert counts[np.argmax(counts)] / point_cloud_instance_mask.sum() > 0.8
            original_instance_id = original_ids_of_current_tree[np.argmax(counts)]

            instance_mask = np.logical_and(measurements["plot"] == file_id, measurements["id"] == original_instance_id)
            measurement = measurements.loc[instance_mask, "dbh"]
            assert len(measurement) == 1
            dbhs.append({"TreeID": instance_id, "DBH [m]": measurement.iloc[0] / 100})

        return dbhs

    def invalid_class_ids(self) -> List[int]:
        """
        IDs of classes that should be discarded or marked as unlabeled during preprocessing.
        """
        return [3]

    def terrain_class_id(self):
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return 2
