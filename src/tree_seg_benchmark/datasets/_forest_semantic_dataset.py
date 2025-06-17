"""ForestSemantic dataset."""

__all__ = ["ForestSemanticDataset"]

import os
from pathlib import Path
from typing import List, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
import pandas as pd
from pointtorch.io import download_file, unzip

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class ForestSemanticDataset(Dataset):
    """
    ForestSemantic dataset published in `Liang, Xinlian, et al. "ForestSemantic: A Dataset for Semantic Learning of \
    Forest from Close-Range Sensing." Geo-spatial Information Science (2024): 1-27. \
    <https://doi.org/10.1080/10095020.2024.2313325>`__.

    By calling the :code:`prepare` method of the class, the following file structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | │   ├── Plot_1.laz
    | │   └── Plot_3.laz
    | ├── downsampling
    | │   ├── Plot_1_downsampling_<voxel-size>_cm_indices.npy
    | │   └── Plot_3_downsampling_<voxel-size>_cm_indices.npy
    | └── metadata
    |     ├── Plot_1_tree_heights.csv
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

    name = "ForestSemantic"

    _files_to_download: List[DownloadFileInfo] = [
        {
            "name": "Plot_1.zip",
            "url": "https://zenodo.org/records/15193973/files/Plot_1.zip?download=1",
            "size": 802306514,
        },
        {
            "name": "Plot_1_Tree_Reference.xlsx",
            "url": "https://zenodo.org/records/15193973/files/Plot_1_Tree_Reference.xlsx?download=1",
            "size": 23719,
        },
        {
            "name": "Plot_3.zip",
            "url": "https://zenodo.org/records/15193973/files/Plot_3.zip?download=1",
            "size": 898525090,
        },
        {
            "name": "Plot_3_Tree_Reference.xlsx",
            "url": "https://zenodo.org/records/15193973/files/Plot_3_Tree_Reference.xlsx?download=1",
            "size": 30316,
        },
        {
            "name": "Plot_5.zip",
            "url": "https://zenodo.org/records/15193973/files/Plot_5.zip?download=1",
            "size": 889600174,
        },
        {
            "name": "Plot_5_Tree_Reference.xlsx",
            "url": "https://zenodo.org/records/15193973/files/Plot_5_Tree_Reference.xlsx?download=1",
            "size": 28643,
        },
    ]

    _files = [
        {
            "ID": "Plot_1",
            "Subset": "test",
            "Country": "Finland",
            "Platform": "TLS",
            "Sensor": "Leica HDS6100",
            "Season": "leaf-on",
            "AcquisitionDate": "April - May 2014",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "light",
            "CrownClosureRemark": "with openings",
            "Understorey": "sparse",
        },
        {
            "ID": "Plot_3",
            "Subset": "test",
            "Country": "Finland",
            "Platform": "TLS",
            "Sensor": "Leica HDS6100",
            "Season": "leaf-on",
            "AcquisitionDate": "April - May 2014",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "",
            "Understorey": "moderate",
        },
        {
            "ID": "Plot_5",
            "Subset": "test",
            "Country": "Finland",
            "Platform": "TLS",
            "Sensor": "Leica HDS6100",
            "Season": "leaf-on",
            "AcquisitionDate": "April - May 2014",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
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
            instance_id_column="point_source_id",
            invalid_instance_id=0,
            classification_column="classification",
            columns_to_drop=[],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

    def _download(self) -> None:
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """

        if self.exists():
            return

        for file_to_download in ForestSemanticDataset._files_to_download:
            file_path = self._tmp_dir / file_to_download["name"]

            if file_path.exists() and file_to_download["size"] == os.path.getsize(file_path):
                continue

            download_file(
                file_to_download["url"],
                file_path,
                progress_bar_desc=f"Download {ForestSemanticDataset.name}, {file_to_download['name']} dataset",
            )

        for file in ForestSemanticDataset._files:
            file_path = (self._tmp_dir / file["ID"]).with_suffix(".zip")
            target_file_path = (self._tmp_dir / file["ID"]).with_suffix(".las")
            if target_file_path.exists():
                continue
            unzip(
                file_path,
                self._tmp_dir,
                progress_bar_desc=f"Unzip {ForestSemanticDataset.name}, {file['ID']}.zip dataset",
            )

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file in ForestSemanticDataset._files:
            unprocessed_file_paths.append((file["ID"], (self._tmp_dir / file["ID"]).with_suffix(".las")))

        return unprocessed_file_paths

    def terrain_class_id(self) -> Optional[int]:
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return 1

    def trunk_class_id(self) -> Optional[int]:
        """
        ID of the trunk class in the semantic segmentation labels of the dataset.
        """
        return 2

    def _get_tree_heights(self, point_cloud, file_id):
        """
        Retrieves tree heights from the measurement files included in the dataset.

        Args:
            point_cloud: Point cloud for which to retrieve the tree heights.
            file_id: ID / name of the point cloud file.

        Returns:
            List of tree heights.
        """

        file_path = self._tmp_dir / f"{file_id}_Tree_Reference.xlsx"

        measurements = pd.read_excel(file_path)

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        tree_heights = []
        for instance_id in unique_instance_ids:
            original_instance_id = self._instance_id_mapping[file_id][instance_id]
            measurement = measurements.loc[measurements["ID"] == original_instance_id, "Height"]
            assert len(measurement) == 1
            tree_heights.append({"TreeID": instance_id, "Height [m]": measurement.iloc[0]})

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

        file_path = self._tmp_dir / f"{file_id}_Tree_Reference.xlsx"

        measurements = pd.read_excel(file_path)

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        dbhs = []
        for instance_id in unique_instance_ids:
            original_instance_id = self._instance_id_mapping[file_id][instance_id]
            measurement = measurements.loc[measurements["ID"] == original_instance_id, "DBH"]
            assert len(measurement) == 1
            dbhs.append({"TreeID": instance_id, "DBH [m]": measurement.iloc[0]})

        return dbhs
