"""FOR-instanceV1 dataset."""

__all__ = ["ForInstanceV1Dataset"]

import os
from pathlib import Path
from typing import List, Literal, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
import pandas as pd
from pointtorch.io import download_file, unzip

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class ForInstanceV1Dataset(Dataset):
    """
    FOR-instanceV1 dataset published in `Puliti, Stefano, et al. "For-Instance: a UAV Laser Scanning Benchmark Dataset \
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

    name = "ForInstanceV1"

    _zip_file: DownloadFileInfo = {
        "name": "FOR-InstanceV1.zip",
        "url": "https://zenodo.org/records/8287792/files/FORinstance_dataset.zip?download=1",
        "size": 1643251814,
    }
    _files = {
        "CULS/plot_1_annotated": {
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
        "CULS/plot_2_annotated": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "absent",
        },
        "CULS/plot_3_annotated": {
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
        "NIBIO/plot_1_annotated": {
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
            "Understorey": "absent",
        },
        "NIBIO/plot_2_annotated": {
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
        "NIBIO/plot_3_annotated": {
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
        "NIBIO/plot_4_annotated": {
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
        "NIBIO/plot_5_annotated": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "absent",
        },
        "NIBIO/plot_6_annotated": {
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
        "NIBIO/plot_7_annotated": {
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
        "NIBIO/plot_8_annotated": {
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
        "NIBIO/plot_9_annotated": {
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
        "NIBIO/plot_10_annotated": {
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
        "NIBIO/plot_11_annotated": {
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
        "NIBIO/plot_12_annotated": {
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
        "NIBIO/plot_13_annotated": {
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
        "NIBIO/plot_16_annotated": {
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
        "NIBIO/plot_17_annotated": {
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
            "Understorey": "absent",
        },
        "NIBIO/plot_18_annotated": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "absent",
        },
        "NIBIO/plot_19_annotated": {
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
        "NIBIO/plot_21_annotated": {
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
        "NIBIO/plot_22_annotated": {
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
            "Understorey": "absent",
        },
        "NIBIO/plot_23_annotated": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "sparse",
        },
        "RMIT/train": {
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
        "RMIT/test": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "moderate",
        },
        "SCION/plot_31_annotated": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "absent",
        },
        "SCION/plot_35_annotated": {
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
        "SCION/plot_39_annotated": {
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
        "SCION/plot_61_annotated": {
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
            "CrownClosureRemark": "closed",
            "Understorey": "absent",
        },
        "SCION/plot_87_annotated": {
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
        "TUWIEN/train": {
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
        "TUWIEN/test": {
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
            "CrownClosureRemark": "with gaps",
            "Understorey": "moderate",
        },
    }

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

        file_path = self._tmp_dir / ForInstanceV1Dataset._zip_file["name"]

        if not file_path.exists() or ForInstanceV1Dataset._zip_file["size"] != os.path.getsize(file_path):
            download_file(
                ForInstanceV1Dataset._zip_file["url"],
                file_path,
                progress_bar_desc=f"Download {ForInstanceV1Dataset.name} dataset",
            )

        files_to_unzip = []
        for file_id in ForInstanceV1Dataset._files:
            if not (self._tmp_dir / file_id).with_suffix(".las").exists():
                files_to_unzip.append(f"{file_id}.las")
        for subset in np.unique([f.split("/", maxsplit=1)[0] for f in ForInstanceV1Dataset._files]):
            tree_data_file_path = self._tmp_dir / subset / f"tree_data_{subset}.csv"
            if not tree_data_file_path.exists():
                files_to_unzip.append(f"{subset}/tree_data_{subset}.csv")

        if len(files_to_unzip) > 0:
            unzip(
                file_path,
                self._tmp_dir,
                items=files_to_unzip,
                progress_bar_desc=f"Unzip {ForInstanceV1Dataset.name} dataset",
            )

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: Paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file_id, file_info in ForInstanceV1Dataset._files.items():
            if self._subset is None or file_info["Subset"] == self._subset:
                unprocessed_file_paths.append((file_id, (self._tmp_dir / file_id).with_suffix(".las")))

        return unprocessed_file_paths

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
