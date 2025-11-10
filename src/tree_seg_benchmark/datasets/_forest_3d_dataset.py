"""Forest 3D dataset."""

__all__ = ["Forest3dDataset"]

import os
from pathlib import Path
from typing import List, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
import pandas as pd
from pointtorch import read
from pointtorch.io import download_file
from scipy.spatial import KDTree
from sklearn.cluster import DBSCAN

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "size": int})


class Forest3dDataset(Dataset):
    """
    Forest 3D dataset published in `Trochta, Jan, et al. "3D Forest: An Application for Descriptions of Three-\
    Dimensional Forest Structures Using Terrestrial LiDAR." PloS One 12.5 (2017): e0176871. \
    <https://doi.org/10.1371/journal.pone.0176871>`__.

    By calling the :code:`prepare` method of the class, the following file structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | │   └── forest_3d.laz
    | ├── downsampling
    | │   └── forest_3d_downsampling_<voxel-size>_cm_indices.npy
    | └── metadata
    |     ├── forest_3d_tree_heights.csv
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

    name = "Forest3D"

    _files_to_download: List[DownloadFileInfo] = [
        {
            "name": "tree_1.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_1.pcd",
            "size": 356353,
        },
        {
            "name": "tree_2.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_2.pcd",
            "size": 241361,
        },
        {
            "name": "tree_3.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_3.pcd",
            "size": 266970,
        },
        {
            "name": "tree_4.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_4.pcd",
            "size": 302317,
        },
        {
            "name": "tree_5.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_5.pcd",
            "size": 30887,
        },
        {
            "name": "tree_6.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_6.pcd",
            "size": 169362,
        },
        {
            "name": "tree_7.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_7.pcd",
            "size": 52742,
        },
        {
            "name": "tree_8.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_8.pcd",
            "size": 63818,
        },
        {
            "name": "tree_9.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_9.pcd",
            "size": 93146,
        },
        {
            "name": "tree_10.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_10.pcd",
            "size": 103189,
        },
        {
            "name": "tree_11.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_11.pcd",
            "size": 41617,
        },
        {
            "name": "tree_12.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_12.pcd",
            "size": 102423,
        },
        {
            "name": "tree_13.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_13.pcd",
            "size": 121275,
        },
        {
            "name": "tree_14.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_14.pcd",
            "size": 96537,
        },
        {
            "name": "tree_15.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_15.pcd",
            "size": 24827,
        },
        {
            "name": "tree_16.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_16.pcd",
            "size": 285520,
        },
        {
            "name": "tree_17.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_17.pcd",
            "size": 99588,
        },
        {
            "name": "tree_18.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_18.pcd",
            "size": 244506,
        },
        {
            "name": "tree_19.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_19.pcd",
            "size": 143876,
        },
        {
            "name": "tree_20.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_20.pcd",
            "size": 61806,
        },
        {
            "name": "tree_21.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_21.pcd",
            "size": 54710,
        },
        {
            "name": "tree_22.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_22.pcd",
            "size": 104400,
        },
        {
            "name": "tree_23.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_23.pcd",
            "size": 67691,
        },
        {
            "name": "tree_24.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_24.pcd",
            "size": 82515,
        },
        {
            "name": "tree_25.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_25.pcd",
            "size": 68778,
        },
        {
            "name": "tree_26.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/tree_26.pcd",
            "size": 87110,
        },
        {
            "name": "base_cloud.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/base_cloud.pcd",
            "size": 4616074,
        },
        {
            "name": "Octree-terrain.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/Octree-terrain.pcd",
            "size": 568311,
        },
        {
            "name": "rest.pcd",
            "url": "https://raw.githubusercontent.com/VUKOZ-OEL/3d-forest-classic-data/refs/heads/master/rest.pcd",
            "size": 336734,
        },
        {
            "name": "deadWood_1.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_1.pcd",
            "size": 4538,
        },
        {
            "name": "deadWood_2.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_2.pcd",
            "size": 16182,
        },
        {
            "name": "deadWood_3.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_3.pcd",
            "size": 10335,
        },
        {
            "name": "deadWood_4.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_4.pcd",
            "size": 35275,
        },
        {
            "name": "deadWood_5.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_5.pcd",
            "size": 30842,
        },
        {
            "name": "deadWood_6.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_6.pcd",
            "size": 21659,
        },
        {
            "name": "deadWood_7.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_7.pcd",
            "size": 19053,
        },
        {
            "name": "deadWood_8.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_8.pcd",
            "size": 12687,
        },
        {
            "name": "deadWood_9.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_9.pcd",
            "size": 18452,
        },
        {
            "name": "deadWood_10.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_10.pcd",
            "size": 7063,
        },
        {
            "name": "deadWood_11.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_11.pcd",
            "size": 17447,
        },
        {
            "name": "deadWood_12.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_12.pcd",
            "size": 19719,
        },
        {
            "name": "deadWood_13.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_13.pcd",
            "size": 15461,
        },
        {
            "name": "deadWood_14.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_14.pcd",
            "size": 6326,
        },
        {
            "name": "deadWood_15.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_15.pcd",
            "size": 10781,
        },
        {
            "name": "deadWood_16.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_16.pcd",
            "size": 8870,
        },
        {
            "name": "deadWood_17.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_17.pcd",
            "size": 7905,
        },
        {
            "name": "deadWood_18.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_18.pcd",
            "size": 8772,
        },
        {
            "name": "deadWood_19.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_19.pcd",
            "size": 5234,
        },
        {
            "name": "deadWood_20.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/deadWood_20.pcd",
            "size": 5150,
        },
        {
            "name": "vegetation.pcd",
            "url": "https://github.com/VUKOZ-OEL/3d-forest-classic-data/raw/refs/heads/master/vegetation.pcd",
            "size": 4181942,
        },
    ]

    _merged_file_size = 0

    _files = {
        "forest_3d": {
            "Subset": "test",
            "Country": "Czech Republic",
            "Platform": "TLS",
            "Sensor": "Leica ScanStation C10",
            "Season": "leaf-off",
            "AcquisitionDate": "2013",
            "StandType": "deciduous",
            "DevelopmentStage": "mature stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "absent",
        }
    }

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
            columns_to_drop=[],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
            drop_unlabeled_points=drop_unlabeled_points,
        )

    def _download(self) -> None:  # pylint: disable=too-many-locals,too-many-statements
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """

        if self.exists():
            return

        for file_to_download in Forest3dDataset._files_to_download:
            file_path = self._tmp_dir / file_to_download["name"]

            if file_path.exists() and file_to_download["size"] == os.path.getsize(file_path):
                continue

            download_file(
                file_to_download["url"],
                file_path,
                progress_bar_desc=f"Download {Forest3dDataset.name}, {file_to_download['name']} dataset",
            )

        point_clouds = []
        classification_list = []
        instance_ids_list = []
        next_instance_id = 1
        for file_to_download in Forest3dDataset._files_to_download:
            if "base_cloud" in file_to_download["name"] or "vegetation" in file_to_download["name"]:
                continue
            file_path = self._tmp_dir / file_to_download["name"]
            point_cloud = read(file_path)
            point_clouds.append(point_cloud)

            class_id = 0

            if "terrain" in file_to_download["name"]:
                class_id = 1

            if "deadWood" in file_to_download["name"]:
                class_id = 2

            if "tree_" in file_to_download["name"]:
                class_id = 4
                instance_ids_list.append(np.full(len(point_cloud), fill_value=next_instance_id, dtype=np.uint32))
                next_instance_id += 1
            else:
                instance_ids_list.append(np.full(len(point_cloud), fill_value=0, dtype=np.uint32))
            classification_list.append(np.full(len(point_cloud), fill_value=class_id, dtype=np.uint32))

        point_cloud = pd.concat(point_clouds)  # type: ignore[assignment]
        del point_clouds
        tree_instance_ids = np.concatenate(instance_ids_list)
        classification_1 = np.concatenate(classification_list)
        kd_tree = KDTree(point_cloud.xyz())

        base_point_cloud = read(self._tmp_dir / "base_cloud.pcd")

        neighbor_dists, neighbor_indices = kd_tree.query(base_point_cloud.xyz(), k=1)

        mask = neighbor_dists <= 0.05

        instance_ids = np.zeros(len(base_point_cloud), dtype=np.uint32)
        classification = np.full(len(base_point_cloud), fill_value=0, dtype=np.uint32)

        instance_ids[mask] = tree_instance_ids[neighbor_indices[mask]]  # type: ignore[index]
        classification[mask] = classification_1[neighbor_indices[mask]]  # type: ignore[index]

        unlabeled_indices = np.flatnonzero(classification == 0)

        # one tree inside the plot is not labeled in the original data
        # the following code automatically extacts  from the vegetation point cloud and labels it

        # get all points in a radius of 6.5 m around the position of the missing tree
        missing_tree_position = np.array([57.66, 574.46], dtype=np.float64)
        kd_tree = KDTree(base_point_cloud.xyz()[unlabeled_indices, :2])
        neighbor_indices = kd_tree.query_ball_point(missing_tree_position, r=6.5)  # type: ignore[assignment]
        unlabeled_indices = unlabeled_indices[neighbor_indices]

        # filter out non-vegetation points
        vegetation_point_cloud = read(self._tmp_dir / "vegetation.pcd")
        kd_tree = KDTree(vegetation_point_cloud.xyz())
        neighbor_dists, _ = kd_tree.query(base_point_cloud.xyz()[unlabeled_indices], k=1)
        mask = neighbor_dists <= 0.05
        unlabeled_indices = unlabeled_indices[mask]

        # cluster the remaining points to remove noise points
        dbscan = DBSCAN(eps=0.2, min_samples=1, n_jobs=-1)
        xyz = base_point_cloud.xyz()[unlabeled_indices]
        xyz[:, 2] *= 0.5
        dbscan.fit(xyz)

        # only keep the largest cluster
        cluster_labels = dbscan.labels_
        cluster_labels = cluster_labels[cluster_labels != -1]
        unique_cluster_labels, cluster_sizes = np.unique(cluster_labels, return_counts=True)

        largest_cluster_idx = np.argmax(cluster_sizes)
        cluster_mask = cluster_labels == unique_cluster_labels[largest_cluster_idx]
        unlabeled_tree_indices = unlabeled_indices[cluster_mask]

        # add points that are close to the cluster again
        kd_tree = KDTree(base_point_cloud.xyz()[unlabeled_tree_indices])
        neighbor_dists, _ = kd_tree.query(base_point_cloud.xyz()[unlabeled_indices], k=1)

        min_z = base_point_cloud.xyz()[unlabeled_tree_indices, 2].min()
        unlabeled_tree_indices = unlabeled_indices[
            np.logical_or(
                cluster_mask,
                np.logical_and(neighbor_dists <= 1.5, (base_point_cloud.xyz()[unlabeled_indices, 2] - min_z) >= 1),
            )
        ]

        classification[unlabeled_tree_indices] = 4
        instance_ids[unlabeled_tree_indices] = next_instance_id

        base_point_cloud["classification"] = classification
        base_point_cloud["instance_id"] = instance_ids

        base_point_cloud.to(self._tmp_dir / "forest_3d.laz")

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        unprocessed_file_paths = []
        for file_id in Forest3dDataset._files:
            unprocessed_file_paths.append((file_id, (self._tmp_dir / file_id).with_suffix(".laz")))

        return unprocessed_file_paths

    def invalid_class_ids(self) -> List[int]:
        """
        IDs of classes that should be discarded or marked as unlabeled during preprocessing.
        """
        return [0]

    def terrain_class_id(self) -> Optional[int]:
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return 1
