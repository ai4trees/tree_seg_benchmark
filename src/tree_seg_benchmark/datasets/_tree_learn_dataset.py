"""TreeLearn dataset."""

__all__ = ["TreeLearnDataset"]

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

from pointtorch.io import download_file

from ._dataset import Dataset


class TreeLearnDataset(Dataset):
    """
    TreeLearn dataset published in `Henrich, Jonathan, et al. "TreeLearn: A Deep Learning Method for Segmenting \
    Individual Trees from Ground-Based LiDAR Forest Point Clouds." Ecological Informatics 84 (2024): 102888. \
    <https://doi.org/10.1016/j.ecoinf.2024.102888>`__

    By calling the :code:`prepare` method of the class, the following file structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | │   └── L1W.laz
    | ├── downsampling
    | │   └── L1W_downsampling_<voxel-size>_cm_indices.npy
    | └── metadata
    |     ├── L1W_tree_heights.csv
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

    name = "TreeLearn"
    _file_name = "L1W.laz"
    _file_size = 341686152
    _file_url = "https://data.goettingen-research-online.de/api/access/datafile/119255?gbrecs=true"

    _files = [
        {
            "ID": "L1W",
            "Size": 212470458,
            "Subset": "test",
            "Country": "Germany",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-off",
            "AcquisitionDate": "February 2021",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "-",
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
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """

        if self.exists():
            return

        file_path = self._tmp_dir / TreeLearnDataset._file_name

        if not file_path.exists() or TreeLearnDataset._file_size != os.path.getsize(file_path):
            download_file(
                TreeLearnDataset._file_url, file_path, progress_bar_desc=f"Download {TreeLearnDataset.name}..."
            )

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        return [(file["ID"], (self._tmp_dir / file["ID"]).with_suffix(".laz")) for file in TreeLearnDataset._files]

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
