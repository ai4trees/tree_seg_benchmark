"""FOR-Instance dataset."""

__all__ = ["ForInstanceDataset"]

import os
from pathlib import Path
from typing import List, Literal, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
import pandas as pd
from pointtorch.io import download_file, unzip

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class ForInstanceDataset(Dataset):
    """
    FOR-Instance dataset published in `Puliti, Stefano, et al. "For-Instance: a UAV Laser Scanning Benchmark Dataset \
    for Semantic and Instance Segmentation of Individual Trees." arXiv preprint arXiv:2309.01279 (2023). \
    <https://arxiv.org/pdf/2309.01279>`__.

    By calling the :code:`prepare` method of the class, the following file structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | │   ├── CULS
    | │   │   ├── plot_1_annotated.laz
    | │   │   └── ...
    | │   └── ...
    | ├── downsampling
    | │   ├── CULS
    | │   │   ├── plot_1_downsampling_<voxel-size>_cm_indices.npy
    | │   │   └── ...
    | │   └── ...
    | └── metadata
    |     ├── CULS
    |     │   ├── plot_1_tree_heights.csv
    |     │   └── ...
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
        subset: Subset of the dataset to download: `"dev"` | `"test"`. If set to :code:`None`, the entire dataset is
            downloaded.
    """

    name = "ForInstance"

    _zip_file: DownloadFileInfo = {
        "name": "FOR-Instance.zip",
        "url": "https://zenodo.org/records/8287792/files/FORinstance_dataset.zip?download=1",
        "size": 1643251814,
    }
    _files = [
        {
            "ID": "CULS/plot_1_annotated",
            "Size": 7019577,
            "Subset": "dev",
            "Country": "Czech Republic",
            "Platform": "ULS",
            "Sensor": "RIEGL VUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "CULS/plot_2_annotated",
            "Size": 14204048,
            "Subset": "test",
            "Country": "Czech Republic",
            "Platform": "ULS",
            "Sensor": "RIEGL VUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "light",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "CULS/plot_3_annotated",
            "Size": 12098116,
            "Subset": "dev",
            "Country": "Czech Republic",
            "Platform": "ULS",
            "Sensor": "RIEGL VUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_1_annotated",
            "Size": 16066588,
            "Subset": "test",
            "Country": "Czech Republic",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_2_annotated",
            "Size": 16638546,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_3_annotated",
            "Size": 16722603,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_4_annotated",
            "Size": 16604564,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_5_annotated",
            "Size": 14075847,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_6_annotated",
            "Size": 11782311,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_7_annotated",
            "Size": 12178841,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_8_annotated",
            "Size": 15494766,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_9_annotated",
            "Size": 13120904,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_10_annotated",
            "Size": 11962311,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_11_annotated",
            "Size": 20283437,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_12_annotated",
            "Size": 22453468,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_13_annotated",
            "Size": 16374332,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_16_annotated",
            "Size": 15326006,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_17_annotated",
            "Size": 18095834,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_18_annotated",
            "Size": 16177210,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_19_annotated",
            "Size": 16234212,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_21_annotated",
            "Size": 15539653,
            "Subset": "dev",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_22_annotated",
            "Size": 16458156,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "timber stand",
            "Stratification": "multi-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "NIBIO/plot_23_annotated",
            "Size": 16530448,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "September 2020",
            "StandType": "coniferous-dominated",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "sparse",
        },
        {
            "ID": "RMIT/train",
            "Size": 6882523,
            "Subset": "dev",
            "Country": "Australia",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "decidous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "RMIT/test",
            "Size": 1706740,
            "Subset": "test",
            "Country": "Australia",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "decidous",
            "DevelopmentStage": "mature stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "light",
            "CrownClosureRemark": "with openings",
            "Understorey": "moderate",
        },
        {
            "ID": "SCION/plot_31_annotated",
            "Size": 12797587,
            "Subset": "test",
            "Country": "New Zealand",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "light",
            "CrownClosureRemark": "with openings",
            "Understorey": "",
        },
        {
            "ID": "SCION/plot_35_annotated",
            "Size": 13423345,
            "Subset": "dev",
            "Country": "New Zealand",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "SCION/plot_39_annotated",
            "Size": 8503546,
            "Subset": "dev",
            "Country": "New Zealand",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "SCION/plot_61_annotated",
            "Size": 13341951,
            "Subset": "test",
            "Country": "New Zealand",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "SCION/plot_87_annotated",
            "Size": 14462030,
            "Subset": "dev",
            "Country": "New Zealand",
            "Platform": "ULS",
            "Sensor": "Riegl miniVUX-1 UAV",
            "Season": "leaf-on",
            "AcquisitionDate": "-",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        {
            "ID": "TUWIEN/train",
            "Size": 40011854,
            "Subset": "dev",
            "Country": "Austria",
            "Platform": "ULS",
            "Sensor": "Riegl VUX-1 UAV",
            "Season": "leaf-off",
            "AcquisitionDate": "26 February 2015",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "moderate",
        },
        {
            "ID": "TUWIEN/test",
            "Size": 10555851,
            "Subset": "test",
            "Country": "Austria",
            "Platform": "ULS",
            "Sensor": "Riegl VUX-1 UAV",
            "Season": "leaf-off",
            "AcquisitionDate": "26 February 2015",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "moderate",
        },
    ]

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
        subset: Optional[Literal["dev", "test"]] = "test",
    ):
        super().__init__(
            data_dir,
            instance_id_column="treeID",
            invalid_instance_id=0,
            subset=subset,
            classification_column="classification",
            columns_to_drop=["red", "green", "blue", "treeSP"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

    def _download(self) -> None:
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """
        if self.exists():
            return

        file_path = self._tmp_dir / ForInstanceDataset._zip_file["name"]

        if file_path.exists() and ForInstanceDataset._zip_file["size"] == os.path.getsize(file_path):
            return

        download_file(
            ForInstanceDataset._zip_file["url"],
            file_path,
            progress_bar_desc=f"Download {ForInstanceDataset.name} dataset",
        )
        unzip(file_path, self._tmp_dir, progress_bar_desc=f"Unzip {ForInstanceDataset.name} dataset")

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: Paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file in ForInstanceDataset._files:
            if self._subset is None or file["Subset"] == self._subset:
                unprocessed_file_paths.append((file["ID"], (self._tmp_dir / file["ID"]).with_suffix(".las")))

        return unprocessed_file_paths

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

    def trunk_class_id(self):
        """
        ID of the trunk class in the semantic segmentation labels of the dataset.
        """
        return 4

    def _get_dbhs(self, point_cloud, file_id):
        """
        Retrieves DBH values from the measurement files included in the dataset.

        Args:
            point_cloud: Point cloud for which to retrieve the DBH values.
            file_id: ID / name of the point cloud file.

        Returns:
            List of DBH values.
        """

        folder = file_id.split("/")[0]

        if folder not in ["RMIT", "TUWIEN"]:
            plot_number = int(file_id.split("_")[1])
        else:
            plot_number = None

        file_path = self._tmp_dir / folder / f"tree_data_{folder}.csv"

        measurements = pd.read_csv(file_path)

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        dbhs = []
        for instance_id in unique_instance_ids:
            original_instance_id = self._instance_id_mapping[file_id][instance_id]
            if plot_number is not None:
                instance_mask = np.logical_and(
                    measurements["plotID"] == plot_number, measurements["treeID"] == original_instance_id
                )
            else:
                instance_mask = measurements["treeID"] == original_instance_id
            measurement = measurements.loc[instance_mask, "DBH"]
            assert len(measurement) <= 1
            if len(measurement) == 1:
                dbh = measurement.iloc[0] / 100
            else:
                dbh = np.nan
            dbhs.append({"TreeID": instance_id, "DBH [m]": dbh})

        return dbhs
