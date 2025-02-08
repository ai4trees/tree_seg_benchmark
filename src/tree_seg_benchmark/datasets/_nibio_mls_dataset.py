"""NibioMlsDataset dataset."""

__all__ = ["NibioMlsDataset"]

import os
from pathlib import Path
from typing import List, Literal, Optional, Sequence, TypedDict, Tuple, Union

from pointtorch.io import download_file, unzip

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class NibioMlsDataset(Dataset):
    """
    NIBIO_MLS dataset published in `Wielgosz, Maciej, et al. "Point2Tree (P2T)—Framework for Parameter Tuning of \
    Semantic and Instance Segmentation Used with Mobile Laser Scanning Data in Coniferous Forest." Remote Sensing \
    15.15 (2023): 3737. <https://doi.org/10.3390/rs15153737>`__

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
        subset: Subset of the dataset to download: `"train"` | `"val"` | `"test"`. If set to :code:`None`, the entire
            dataset is downloaded.
    """

    name = "NIBIO_MLS"
    _zip_file: DownloadFileInfo = {
        "name": "NIBIO_MLS.zip",
        "url": "https://zenodo.org/records/12754726/files/NIBIO_MLS.zip?download=1",
        "size": 1346283965,
    }

    _files = [
        {"id": "train/burum2_tile_-75_0", "size": 4771424, "subset": "train"},
        {"id": "train/burum2_tile_-75_-25", "size": 1279763, "subset": "train"},
        {"id": "train/plot56_tile_0_0", "size": 9032603, "subset": "train"},
        {"id": "train/plot56_tile_0_-25", "size": 5260454, "subset": "train"},
        {"id": "train/plot57_tile_0_0", "size": 11677231, "subset": "train"},
        {"id": "train/plot57_tile_0_-25", "size": 8512064, "subset": "train"},
        {"id": "train/plot67_tile_0_0", "size": 35065714, "subset": "train"},
        {"id": "train/plot67_tile_0_-25", "size": 26380935, "subset": "train"},
        {"id": "train/plot70_tile_0_0", "size": 5666873, "subset": "train"},
        {"id": "train/plot70_tile_0_-25", "size": 3752740, "subset": "train"},
        {"id": "train/plot71_tile_0_0", "size": 41031050, "subset": "train"},
        {"id": "train/plot71_tile_0_-25", "size": 35688963, "subset": "train"},
        {"id": "train/plot72_tile_0_0", "size": 5840453, "subset": "train"},
        {"id": "train/plot72_tile_0_-25", "size": 5838079, "subset": "train"},
        {"id": "train/plot73_tile_0_0", "size": 34658867, "subset": "train"},
        {"id": "train/plot73_tile_0_-25", "size": 18332562, "subset": "train"},
        {"id": "train/plot82_tile_0_0", "size": 1593224, "subset": "train"},
        {"id": "train/plot82_tile_0_-25", "size": 1326803, "subset": "train"},
        {"id": "train/plot83_tile_0_0", "size": 3437564, "subset": "train"},
        {"id": "train/plot83_tile_0_-25", "size": 2702017, "subset": "train"},
        {"id": "train/plot84_tile_0_0", "size": 44935598, "subset": "train"},
        {"id": "train/plot84_tile_0_-25", "size": 62530321, "subset": "train"},
        {"id": "train/plot85_tile_0_0", "size": 5930717, "subset": "train"},
        {"id": "train/plot85_tile_0_-25", "size": 2688471, "subset": "train"},
        {"id": "train/plot86_tile_0_0", "size": 4862954, "subset": "train"},
        {"id": "train/plot86_tile_0_-25", "size": 5617484, "subset": "train"},
        {"id": "train/plot89_tile_0_0", "size": 2662136, "subset": "train"},
        {"id": "train/plot89_tile_0_-25", "size": 2498957, "subset": "train"},
        {"id": "train/plot104_tile_0_0", "size": 4269192, "subset": "train"},
        {"id": "train/plot104_tile_0_-25", "size": 3173504, "subset": "train"},
        {"id": "train/plot107_tile_0_0", "size": 5007955, "subset": "train"},
        {"id": "train/plot107_tile_0_-25", "size": 4942045, "subset": "train"},
        {"id": "val/burum2_tile_-100_0", "size": 1691418, "subset": "val"},
        {"id": "val/plot56_tile_-25_0", "size": 8647238, "subset": "val"},
        {"id": "val/plot57_tile_-25_0", "size": 9821154, "subset": "val"},
        {"id": "val/plot67_tile_-25_0", "size": 37508685, "subset": "val"},
        {"id": "val/plot70_tile_-25_0", "size": 5924443, "subset": "val"},
        {"id": "val/plot71_tile_-25_0", "size": 39613859, "subset": "val"},
        {"id": "val/plot72_tile_-25_0", "size": 2696254, "subset": "val"},
        {"id": "val/plot73_tile_-25_0", "size": 30141762, "subset": "val"},
        {"id": "val/plot82_tile_-25_0", "size": 2035812, "subset": "val"},
        {"id": "val/plot83_tile_-25_0", "size": 7000596, "subset": "val"},
        {"id": "val/plot84_tile_-25_0", "size": 48062350, "subset": "val"},
        {"id": "val/plot85_tile_-25_0", "size": 4666585, "subset": "val"},
        {"id": "val/plot86_tile_-25_0", "size": 3499120, "subset": "val"},
        {"id": "val/plot89_tile_-25_0", "size": 2820673, "subset": "val"},
        {"id": "val/plot104_tile_-25_0", "size": 4366301, "subset": "val"},
        {"id": "val/plot107_tile_-25_0", "size": 4909471, "subset": "val"},
        {"id": "test/burum2_tile_-100_-25", "size": 439906, "subset": "test"},
        {"id": "test/plot56_tile_-25_-25", "size": 6798840, "subset": "test"},
        {"id": "test/plot57_tile_-25_-25", "size": 6322758, "subset": "test"},
        {"id": "test/plot67_tile_-25_-25", "size": 36997114, "subset": "test"},
        {"id": "test/plot70_tile_-25_-25", "size": 7019101, "subset": "test"},
        {"id": "test/plot71_tile_-25_-25", "size": 43939242, "subset": "test"},
        {"id": "test/plot72_tile_-25_-25", "size": 4168559, "subset": "test"},
        {"id": "test/plot73_tile_-25_-25", "size": 24912984, "subset": "test"},
        {"id": "test/plot82_tile_-25_-25", "size": 2822889, "subset": "test"},
        {"id": "test/plot83_tile_-25_-25", "size": 5546149, "subset": "test"},
        {"id": "test/plot84_tile_-25_-25", "size": 53598736, "subset": "test"},
        {"id": "test/plot85_tile_-25_-25", "size": 2715564, "subset": "test"},
        {"id": "test/plot86_tile_-25_-25", "size": 6299883, "subset": "test"},
        {"id": "test/plot89_tile_-25_-25", "size": 2437964, "subset": "test"},
        {"id": "test/plot104_tile_-25_-25", "size": 3703114, "subset": "test"},
        {"id": "test/plot107_tile_-25_-25", "size": 4336005, "subset": "test"},
    ]

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        subset: Optional[Literal["train", "val", "test"]] = None,
    ):
        super().__init__(
            data_dir,
            instance_id_column="treeID",
            invalid_instance_id=0,
            classification_column="label",
            columns_to_drop=["red", "green", "blue"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
        )
        self._subset = subset

    def _download(self):
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """
        if self.exists():
            return

        zip_file_path = self._tmp_dir / NibioMlsDataset._zip_file["name"]

        if not zip_file_path.exists() or os.path.getsize(zip_file_path) != NibioMlsDataset._zip_file["size"]:
            download_file(
                NibioMlsDataset._zip_file["url"],
                zip_file_path,
                progress_bar_desc=f"Download {NibioMlsDataset.name} dataset",
            )

        target_files_exist = True

        for file in NibioMlsDataset._files:
            file_path = (self._tmp_dir / "NIBIO_MLS" / file["id"]).with_suffix(".las")
            if not file_path.exists():
                target_files_exist = False
                break

        if not target_files_exist:
            unzip(zip_file_path, self._tmp_dir, progress_bar_desc=f"Unzip {NibioMlsDataset.name} dataset")

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        return [
            (file["id"], (self._tmp_dir / "NIBIO_MLS" / file["id"]).with_suffix(".las"))
            for file in NibioMlsDataset._files
        ]

    def terrain_class_id(self):
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return 1

    def trunk_class_id(self):
        """
        ID of the trunk class in the semantic segmentation labels of the dataset.
        """
        return 4
