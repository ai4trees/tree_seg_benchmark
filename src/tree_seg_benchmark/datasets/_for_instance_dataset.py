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
        {"id": "CULS/plot_1_annotated", "size": 9013458, "subset": "dev"},
        {"id": "CULS/plot_2_annotated", "size": 22752604, "subset": "test"},
        {"id": "CULS/plot_3_annotated", "size": 17459824, "subset": "dev"},
        {"id": "NIBIO/plot_1_annotated", "size": 27751470, "subset": "test"},
        {"id": "NIBIO/plot_2_annotated", "size": 27690306, "subset": "dev"},
        {"id": "NIBIO/plot_3_annotated", "size": 28933354, "subset": "dev"},
        {"id": "NIBIO/plot_4_annotated", "size": 31810600, "subset": "dev"},
        {"id": "NIBIO/plot_5_annotated", "size": 26489403, "subset": "test"},
        {"id": "NIBIO/plot_6_annotated", "size": 24617569, "subset": "dev"},
        {"id": "NIBIO/plot_7_annotated", "size": 26386184, "subset": "dev"},
        {"id": "NIBIO/plot_8_annotated", "size": 28183665, "subset": "dev"},
        {"id": "NIBIO/plot_9_annotated", "size": 27957961, "subset": "dev"},
        {"id": "NIBIO/plot_10_annotated", "size": 20782090, "subset": "dev"},
        {"id": "NIBIO/plot_11_annotated", "size": 33649266, "subset": "dev"},
        {"id": "NIBIO/plot_12_annotated", "size": 43608205, "subset": "dev"},
        {"id": "NIBIO/plot_13_annotated", "size": 35811319, "subset": "dev"},
        {"id": "NIBIO/plot_16_annotated", "size": 29183242, "subset": "dev"},
        {"id": "NIBIO/plot_17_annotated", "size": 36292965, "subset": "test"},
        {"id": "NIBIO/plot_18_annotated", "size": 35784008, "subset": "test"},
        {"id": "NIBIO/plot_19_annotated", "size": 37066430, "subset": "dev"},
        {"id": "NIBIO/plot_21_annotated", "size": 30645642, "subset": "dev"},
        {"id": "NIBIO/plot_22_annotated", "size": 32909794, "subset": "test"},
        {"id": "NIBIO/plot_23_annotated", "size": 32183658, "subset": "test"},
        {"id": "RMIT/train", "size": 7537357, "subset": "dev"},
        {"id": "RMIT/test", "size": 1858234, "subset": "test"},
        {"id": "SCION/plot_31_annotated", "size": 16470766, "subset": "test"},
        {"id": "SCION/plot_35_annotated", "size": 17844769, "subset": "dev"},
        {"id": "SCION/plot_39_annotated", "size": 10284976, "subset": "dev"},
        {"id": "SCION/plot_61_annotated", "size": 20286074, "subset": "test"},
        {"id": "SCION/plot_87_annotated", "size": 18614764, "subset": "dev"},
        {"id": "TUWIEN/train", "size": 50978553, "subset": "dev"},
        {"id": "TUWIEN/test", "size": 15137808, "subset": "test"},
    ]

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        subset: Optional[Literal["dev", "test"]] = "test",
    ):
        super().__init__(
            data_dir,
            instance_id_column="treeID",
            invalid_instance_id=0,
            classification_column="classification",
            columns_to_drop=["red", "green", "blue", "treeSP"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
        )
        self._subset = subset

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
            if self._subset is None or file["subset"] == self._subset:
                unprocessed_file_paths.append((file["id"], (self._tmp_dir / file["id"]).with_suffix(".las")))

        return unprocessed_file_paths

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
