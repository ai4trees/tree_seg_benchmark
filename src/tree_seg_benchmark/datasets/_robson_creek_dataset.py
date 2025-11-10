"""Robson Creek dataset."""

__all__ = ["RobsonCreekDataset"]

import os
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Tuple, Union

from pointtorch.io import download_file, unzip

from ._dataset import Dataset


class RobsonCreekDataset(Dataset):
    """
    Robson Creek dataset published in `Cherlet, Wout, et al. "Benchmarking Tree Instance Segmentation of Terrestrial \
    Laser Scanning Point Clouds." ISPRS Journal of Photogrammetry and Remote Sensing 231 (2026): 230-247. \
    <https://doi.org/10.1016/j.isprsjprs.2025.10.033>`__. By calling the :code:`prepare` method of the class, the
    following file structure is created in the given target directory:

    | data-dir
    | ├── data
    | │   └── ofental.laz
    | ├── downsampling
    | │   └── robsoncreek_downsampling_<voxel-size>_cm_indices.npy
    | └── metadata
    |     ├── robsoncreek_tree_heights.csv
    |     └── ...

    In the :code:`data` directory, the point cloud files of the dataset are stored. The :code:`downsampling` directory
    is created if :code:`voxel_size` is not :code:`None`. In the directory, numpy files containing the indices of the
    points remaining after the downsampling are stored for each point cloud file. In the :code:`metadata` directory
    several CSV files containing metadata about the dataset (e.g. distribution of tree heights and DBHs) are stored.

    Args:
        data_dir: Path of the directory in which to store the dataset.
        subset: Subset of the dataset to download. If set to :code:`None`, the entire dataset is downloaded.
        downsampling_voxel_sizes: Voxel sizes for creating a downsampled versions of the dataset using voxel-based
            subsampling. Can be either a single value or a sequence of values. If set to :code:`None`, no downsampled
            versions of the dataset are created. Defaults to :code:`None`.
        drop_unlabeled_points: Whether unlabeled points should be removed from the point clouds. Defaults to
            :code:`False`.
    """

    name = "RobsonCreek"

    _file_name = "robson_creek.zip"
    _file_size = 2899743168
    _file_url = "https://zenodo.org/records/16875688/files/robsoncreek.zip?download=1"

    _files = {
        "robsoncreek_train": {
            "Subset": "train",
            "Platform": "TLS",
            "Country": "Australia",
            "Sensor": "RIEGL VZ-400",
            "Season": "leaf-on",
            "AcquisitionDate": "July and August 2018",
            "StandType": "decidious",
            "DevelopmentStage": "mature stand",
            "Stratification": "two-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "dense",
        },
        "robsoncreek_val": {
            "Subset": "val",
            "Platform": "TLS",
            "Country": "Australia",
            "Sensor": "RIEGL VZ-400",
            "Season": "leaf-on",
            "AcquisitionDate": "July and August 2018",
            "StandType": "decidious",
            "DevelopmentStage": "mature stand",
            "Stratification": "two-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "dense",
        },
        "robsoncreek_test": {
            "Subset": "test",
            "Platform": "TLS",
            "Country": "Australia",
            "Sensor": "RIEGL VZ-400",
            "Season": "leaf-on",
            "AcquisitionDate": "July and August 2018",
            "StandType": "decidious",
            "DevelopmentStage": "mature stand",
            "Stratification": "two-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "dense",
        },
    }

    def __init__(
        self,
        data_dir: Union[str, Path],
        subset: Optional[Literal["train", "val", "test"]] = "test",
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
    ):
        super().__init__(
            data_dir,
            subset=subset,
            instance_id_column="instance",
            invalid_instance_id=-1,
            classification_column="semantic",
            columns_to_drop=[],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

    def _download(self):
        if self.exists():
            return

        self._tmp_dir.mkdir(exist_ok=True, parents=True)

        file_path = self._tmp_dir / RobsonCreekDataset._file_name

        if not file_path.exists() or RobsonCreekDataset._file_size != os.path.getsize(file_path):
            download_file(
                RobsonCreekDataset._file_url,
                file_path,
                progress_bar_desc=f"Download {RobsonCreekDataset.name} dataset...",
            )
            unzip(file_path, self._tmp_dir, progress_bar_desc=f"Unzip {RobsonCreekDataset.name} dataset")

        files_to_unzip = []
        for file_id in RobsonCreekDataset._files:
            if not (self._tmp_dir / file_id).with_suffix(".ply").exists():
                files_to_unzip.append(f"{file_id}.ply")

        if len(files_to_unzip) > 0:
            unzip(
                file_path,
                self._tmp_dir,
                items=files_to_unzip,
                progress_bar_desc=f"Unzip {RobsonCreekDataset.name} dataset",
            )

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file_id, file_info in RobsonCreekDataset._files.items():
            if self._subset is None or file_info["Subset"] == self._subset:
                unprocessed_file_paths.append((file_id, (self._tmp_dir / file_id).with_suffix(".ply")))

        return unprocessed_file_paths
