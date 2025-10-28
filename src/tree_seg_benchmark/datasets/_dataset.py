"""Base class for implementing datasets."""

__all__ = ["Dataset"]

import abc
from copy import copy
import logging
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Union, Sequence, TypedDict, Tuple, cast

import h5py
import numpy as np
import numpy.typing as npt
import pandas as pd
from pointtorch import read, PointCloud
from pointtorch.operations.numpy import voxel_downsampling
from pointtree.operations import cloth_simulation_filtering, create_digital_terrain_model, distance_to_dtm
from scipy.spatial import KDTree

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DBH = TypedDict("DBH", {"TreeID": int, "DBH [m]": float})
FileInfo = TypedDict(
    "FileInfo",
    {
        "Subset": str,
        "Country": str,
        "Platform": str,
        "Sensor": str,
        "Season": str,
        "AcquisitionDate": str,
        "StandType": str,
        "DevelopmentStage": str,
        "Stratification": str,
        "CrownClosure": str,
        "CrownClosureRemark": str,
        "Understorey": str,
    },
)
FileMetadata = TypedDict(
    "FileMetadata",
    {
        "File": str,
        "Subset": str,
        "Country": str,
        "Platform": str,
        "Sensor": str,
        "Season": str,
        "AcquisitionDate": str,
        "StandType": str,
        "DevelopmentStage": str,
        "Stratification": str,
        "CrownClosure": str,
        "CrownClosureRemark": str,
        "Understorey": str,
        "TreeHeightMean": float,
        "TreeHeightStd": float,
        "TreeHeightMin": float,
        "TreeHeightMax": float,
        "DBHMean": float,
        "DBHStd": float,
        "DBHMin": float,
        "DBHMax": float,
    },
)
HistogramEntry = TypedDict("HistogramEntry", {"Start": float, "End": float, "Count": int})
TreeHeight = TypedDict("TreeHeight", {"TreeID": int, "Height [m]": float})


class Dataset(abc.ABC):  # pylint: disable=too-many-instance-attributes
    """
    Base class for implementing datasets.

    By calling the :code:`prepare` method of the class, the following folder structure is created in the given target
    directory:

    | data-dir
    | ├── data
    | ├── downsampling
    | └── metadata

    In the :code:`data` directory, the point cloud files of the dataset are stored. The :code:`downsampling` directory
    is created if :code:`downsampling_voxel_sizes` is not :code:`None`. In the directory, numpy files containing the
    indices of the points remaining after the downsampling are stored for each point cloud file. In the :code:`metadata`
    directory several CSV files containing metadata about the dataset (e.g. distribution of tree heights and DBHs) are
    stored.

    Args:
        data_dir: Path of the directory in which to store the dataset.
        instance_id_column: Name of the point cloud column containing the tree instance IDs.
        invalid_instance_id: Instance ID assigned to points not belonging to any instance.
        subset: Subset of the dataset to download. If set to :code:`None`, the entire dataset is downloaded.
        classification_column: Name of the point cloud column containing the semantic segmentation labels, if the
            dataset contains such labels. Defaults to :code:`None`.
        columns_to_drop: Names of the point cloud columns that should be dropped during preprocessing. Defaults to
            :code:`None`.
        downsampling_voxel_sizes: Voxel sizes for creating a downsampled versions of the dataset using voxel-based
            subsampling. Can be either a single value or a sequence of values. If set to :code:`None`, no downsampled
            versions of the dataset are created. Defaults to :code:`None`.
        drop_unlabeled_points: Whether unlabeled points should be removed from the point clouds. Defaults to
            :code:`False`.
        tree_height_dist_interval: Bin size for computing the histogram of tree heights (in meter). Defaults to 5 m.
        tree_height_dist_max: Height at which the histogram of the tree heights is cut off (in meter). Defaults to 60 m.
        dbh_dist_interval: Bin size for computing the histogram of trunk diameters at breast height (in meter), if the
            dataset contains DBH data. Defaults to 0.02 m.
        dbh_dist_max: DBH value at which the histogram of the DBH values is cut off (in meter). Defaults to 1.5 m.
        point_density_tile_width: Tile width to use for computing the dataset's point density (in meter). Defaults to
            1 m.
    """

    name = "BaseDataset"
    _files: Dict[str, FileInfo] = {}

    def __init__(  # pylint: disable=too-many-positional-arguments
        self,
        data_dir: Union[str, Path],
        instance_id_column: str,
        invalid_instance_id: int,
        subset: Optional[str] = None,
        classification_column: Optional[str] = None,
        columns_to_drop: Optional[Sequence[str]] = None,
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
        tree_height_dist_interval: float = 5.0,
        tree_height_dist_max: float = 60.0,
        dbh_dist_interval: float = 0.02,
        dbh_dist_max: float = 1.5,
        point_density_tile_width: float = 1,
    ):
        if not isinstance(data_dir, Path):
            data_dir = Path(data_dir)
        self._tmp_dir = data_dir / self.name / "tmp"
        self._data_dir = data_dir / self.name / "data"
        self._metadata_dir = data_dir / self.name / "metadata"
        self._processing_status_file = self._data_dir / "processing_status.h5"

        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._metadata_dir.mkdir(parents=True, exist_ok=True)

        self._downsampling_dir = None
        if downsampling_voxel_sizes is not None:
            self._downsampling_dir = data_dir / self.name / "downsampling"
            self._downsampling_dir.mkdir(parents=True, exist_ok=True)

        self._subset = subset
        self._instance_id_column = instance_id_column
        self._invalid_instance_id = invalid_instance_id
        self._classification_column = classification_column
        self._columns_to_drop = columns_to_drop
        self._downsampling_voxel_sizes = downsampling_voxel_sizes
        self._drop_unlabeled_points = drop_unlabeled_points

        self._tree_height_dist_interval = tree_height_dist_interval
        self._tree_height_dist_max = tree_height_dist_max

        if (
            np.abs(
                np.floor(self._tree_height_dist_max / self._tree_height_dist_interval) * self._tree_height_dist_interval
                - self._tree_height_dist_max
            )
            > 1e-10
        ):
            raise ValueError(
                "Max height for computing the tree height distribution must be a multiple of the interval size."
            )

        self._dbh_dist_interval = dbh_dist_interval
        self._dbh_dist_max = dbh_dist_max

        if (
            np.abs(
                np.floor(self._dbh_dist_max / self._dbh_dist_interval) * self._dbh_dist_interval - self._dbh_dist_max
            )
            > 1e-10
        ):
            raise ValueError("Max height for computing the DBH distribution must be a multiple of the interval size.")

        self._point_density_tile_width = point_density_tile_width

        self._instance_id_mapping: Dict[str, npt.NDArray] = {}

    @abc.abstractmethod
    def _download(self) -> None:
        """
        This method should be overwritten in subclasses to download the dataset if it does not yet exist in the
        target directory.
        """

    @abc.abstractmethod
    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        This method should be overwritten in subclasses and return the paths of the files to preprocess.
        """

    def _file_infos(self) -> Dict[str, FileInfo]:
        """
        Returns:
            Dictionary containing the IDs (keys) and file infos (values) of the files in the datasets.
        """
        return self.__class__._files  # pylint: disable=protected-access

    def files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the preprocessed files in the dataset.
        """

        files = []
        for file_id, file_info in self._file_infos().items():
            if self._subset is None or file_info["Subset"] == self._subset:
                files.append((file_id, (self._data_dir / file_id).with_suffix(".laz")))

        return files

    def metadata(self, file_id: Optional[str] = None) -> Dict[str, FileMetadata]:
        """
        Args:
            file_id: ID of the file for which to return the metadata.

        Returns: Metadata about the point cloud files in the dataset.
        """
        if not self.exists():
            raise ValueError(f"The {self.__class__.name} dataset must be preprocessed to obtain metadata.")

        metadata: Dict[str, FileMetadata] = {}

        if file_id is not None:
            files = [(file_id, self._file_infos()[file_id])]
        else:
            files = list(self._file_infos().items())
        for fid, file_info in files:
            file_metadata: FileMetadata = copy(file_info)  # type: ignore[assignment]
            file_metadata["File"] = fid

            if self._subset is not None and file_metadata["Subset"] != self._subset:
                continue

            dataset_stats = pd.read_csv(self._metadata_dir / f"{fid}_stats.csv")
            assert len(dataset_stats) == 1

            for column in dataset_stats.columns:
                file_metadata[column] = dataset_stats[column].iloc[0]  # type: ignore[literal-required]

            tree_height_stats = pd.read_csv(self._metadata_dir / f"{fid}_tree_height_stats.csv")
            assert len(tree_height_stats) == 1

            for column in tree_height_stats.columns:
                file_metadata[f"TreeHeight{column}"] = (  # type: ignore[literal-required]
                    tree_height_stats[column].iloc[0]
                )

            dbh_file_path = self._metadata_dir / f"{fid}_dbh_stats.csv"
            if dbh_file_path.exists():
                dbh_stats = pd.read_csv(dbh_file_path)
                assert len(dbh_stats) == 1

                for column in dbh_stats.columns:
                    file_metadata[f"DBH{column}"] = dbh_stats[column].iloc[0]  # type: ignore[literal-required]

            metadata[fid] = file_metadata

        return metadata

    def exists(self, file_id: Optional[str] = None) -> bool:
        """
        Returns: Wether the dataset already exists in the target directory.

        Args:
            file_id: ID / name of the point cloud for which to check existence. Defaults to :code:`None`, which means
                that it is checked whether the entire dataset exists.
        """

        files = []
        if file_id is None:
            for fid, file_info in self._file_infos().items():
                files.append({"ID": fid, **file_info})
        else:
            for fid, file_info in self._file_infos().items():
                if fid == file_id:
                    files.append({"ID": fid, **file_info})

        if not self._processing_status_file.exists():
            return False

        with h5py.File(self._processing_status_file, "r") as status_file:
            for file in files:
                if self._subset is not None and file["Subset"] != self._subset:
                    continue

                file_path = (self._data_dir / cast(str, file["ID"])).with_suffix(".laz")

                if not file_path.exists() or not status_file.attrs.get(file["ID"]):
                    return False

        return True

    def invalid_class_ids(self) -> List[int]:
        """
        IDs of classes that should be discarded or marked as unlabeled during preprocessing.
        """
        return []

    def terrain_class_id(self) -> Optional[int]:
        """
        ID of the terrain class in the semantic segmentation labels of the dataset.
        """
        return None

    def trunk_class_id(self) -> Optional[int]:
        """
        ID of the trunk class in the semantic segmentation labels of the dataset.
        """
        return None

    def prepare(self):  # pylint: disable=too-many-branches
        """
        Downloads and preprocesses the dataset if it does not yet exist in the target directory.

        The following preprocessing steps are applied:

        1. The columns specified in :code:`columns_to_drop` are deleted from the point cloud files.
        2. The columns containing the tree instance IDs and the semantic segmentation labels (if such labels exist), are
           renamed to :code:`instance_id` and :code:`classification`, respectively.
        3. The valid instance IDs are mapped to a consecutive range starting with 1. All points not belonging to any
           instance are assigned the ID 0.
        4. The distribution of tree heights is computed (mean, minium, maximum, standard deviation, histogram). If the
           dataset contains tree height measurements, those values are used. Otherwise, the tree heights are computed
           from the point clouds based on the instance labels. The histogram is stored in a file named
           :code:`<point cloud name>_tree_height_dist.csv` in the :code:`metadata` folder. The other statistics are
           stored in a file named :code:`<point cloud name>_tree_height_stats.csv` in the :code:`metadata`
           folder. The individual tree heights are stored in a file named :code:`<point cloud name>_tree_heights.csv` in
           the :code:`metadata` folder.
        5. The distribution of trunk diameters at breast height (DBH) is computed, if the dataset contains DBH
           measurements (mean, minimum, maximum, standard deviation, histogram). The histogram is stored in a file named
           :code:`<point cloud name>_dbh_dist.csv` in the :code:`metadata` folder. The other statistics are stored in a
           file named :code:`<point cloud name>_dbh_stats.csv` in the :code:`metadata` folder.
        6. The following descriptive statistics of the point clouds are computed: point count, point density, and number
           of trees. To compute the point density, the point clouds are divided into 2D tiles with a width of
           :code:`point_density_tile_width`. The outermost tiles are discarded and the point
           density is then computed by counting the number of points within each remaining tile and dividing it by the
           total area of the tiles. The point density of each point cloud is stored in a file named
           :code:`<point cloud name>_point_density.csv` in the :code:`metadata` folder.
        7. If :code:`point_density_tile_width` is not :code:`None`, a downsampled version of the point clouds is created
           and the indices of the points remaining after downsampling are stored as numpy files in the
           :code:`downsampling` folder.
        """
        if self.exists():
            return

        self._download()

        for file_id, file_path in self._unprocessed_files():
            if self.exists(file_id=str(file_id)):
                continue

            with h5py.File(self._processing_status_file, "a") as status_file:
                status_file.attrs[file_id] = False

            logger.info("Preprocess %s, %s...", self.__class__.name, file_id)

            preprocessed_file_path = (self._data_dir / file_id).with_suffix(".laz")

            point_cloud = read(file_path)

            point_cloud = self._initial_preprocessing_steps(point_cloud, file_id)

            if self._drop_unlabeled_points:
                point_cloud = self._remove_unlabeled_points(point_cloud)
            else:
                point_cloud = self._mark_unlabeled_points(point_cloud)

            # drop unnecessary columns
            if self._columns_to_drop is None:
                columns_to_drop = []
            else:
                columns_to_drop = copy(self._columns_to_drop)

            if self._instance_id_column != "instance_id":
                columns_to_drop.append("instance_id")
            if self._classification_column != "classification":
                columns_to_drop.append("classification")
            point_cloud.drop(columns_to_drop, axis=1, inplace=True, errors="ignore")

            # rename columns
            columns_to_rename = {self._instance_id_column: "instance_id", self._classification_column: "classification"}
            point_cloud.rename(columns_to_rename, axis=1, inplace=True, errors="ignore")

            # map instance IDs to consecutive range
            point_cloud = self._remap_instance_ids(point_cloud, file_id)

            # compute tree height and DBH distribution
            self.compute_tree_height_distribution(point_cloud, file_id)
            self.compute_dbh_distribution(point_cloud, file_id)
            self.compute_dataset_statistics(point_cloud, file_id)

            # downsample point clouds
            if self._downsampling_voxel_sizes is not None:
                if isinstance(self._downsampling_voxel_sizes, float):
                    voxel_sizes = [self._downsampling_voxel_sizes]
                else:
                    voxel_sizes = self._downsampling_voxel_sizes

                for voxel_size in voxel_sizes:
                    downsampled_indices_file_path = (
                        self._downsampling_dir / f"{file_id}_downsampling_{int(voxel_size * 100)}_cm_indices"
                    )

                    _, selected_indices, _ = voxel_downsampling(
                        point_cloud.xyz(), voxel_size=voxel_size, point_aggregation="nearest_neighbor"
                    )

                    downsampled_indices_file_path.parent.mkdir(parents=True, exist_ok=True)

                    np.save(downsampled_indices_file_path, selected_indices)

            preprocessed_file_path.parent.mkdir(exist_ok=True, parents=True)
            point_cloud.to(preprocessed_file_path)

            with h5py.File(self._processing_status_file, "a") as status_file:
                status_file.attrs[file_id] = True

        shutil.rmtree(self._tmp_dir)

    def _initial_preprocessing_steps(  # pylint: disable=unused-argument]
        self, point_cloud: PointCloud, file_id: str
    ) -> PointCloud:
        """
        This method can be overwritten in subclasses to implement additional preprocessing steps that should be executed
        before applying the preprocessing steps implemented in this class.

        Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID / name of the point cloud to preprocess.
        """

        return point_cloud

    def _remove_unlabeled_points(self, point_cloud: PointCloud) -> PointCloud:
        """
        Removes points whose classification label is in :code:`self.invalid_class_ids`.

        Args:
            Point cloud to be filtered.

        Returns:
            Filtered point cloud.
        """

        if "classification" in point_cloud.columns:
            filter_mask = np.in1d(point_cloud["classification"].to_numpy(), self.invalid_class_ids())
            point_cloud = point_cloud[~filter_mask].copy()  # type: ignore[assignment]
        return point_cloud

    def _mark_unlabeled_points(self, point_cloud: PointCloud) -> PointCloud:
        """
        Marks points whose classification label is in :code:`self.invalid_class_ids`.

        Args:
            Point cloud to be filtered.

        Returns:
            Point cloud with an added column :code:`is_labeled` indicating which points are labeled.
        """

        is_labeled = np.ones(len(point_cloud), dtype=np.uint8)

        if "classification" in point_cloud.columns:
            filter_mask = np.in1d(point_cloud["classification"].to_numpy(), self.invalid_class_ids())
            is_labeled[filter_mask] = 0

        point_cloud["is_labeled"] = is_labeled
        return point_cloud

    def _remap_instance_ids(self, point_cloud: PointCloud, file_id: str) -> PointCloud:
        """
        Remaps tree instance IDs to a consecutive range.

        Args:
            point_cloud: Point cloud for which to remap the tree instance IDs.
            file_id: ID / name of the point cloud file.

        Returns:
            Point cloud with remapped instance IDs.
        """

        instance_ids = point_cloud["instance_id"].to_numpy()
        unique_instance_ids = np.unique(instance_ids)
        unique_instance_ids = unique_instance_ids[unique_instance_ids != self._invalid_instance_id]

        self._instance_id_mapping[file_id] = np.zeros(len(unique_instance_ids) + 1, dtype=unique_instance_ids.dtype)
        self._instance_id_mapping[file_id][0] = self._invalid_instance_id
        for idx, instance_id in enumerate(unique_instance_ids):
            self._instance_id_mapping[file_id][idx + 1] = instance_id
            point_cloud.loc[instance_ids == instance_id, "instance_id"] = idx + 1

        point_cloud.loc[instance_ids == self._invalid_instance_id, "instance_id"] = 0
        point_cloud["instance_id"] = point_cloud["instance_id"].astype(np.uint32)

        return point_cloud

    def _get_tree_heights(  # pylint: disable=unused-argument, too-many-locals
        self, point_cloud: PointCloud, file_id: str
    ) -> List[TreeHeight]:
        """
        Computes tree heights by constructing a digital terrain model and computing the maximum distance of the points
        of each tree instance to the terrain.

        Args:
            point_cloud: Point cloud for which to compute the tree heights.
            file_id: ID / name of the point cloud file.

        Returns:
            List of tree heights.
        """

        classification = point_cloud["classification"].to_numpy() if "classification" in point_cloud.columns else None

        terrain_class_id = self.terrain_class_id()  # pylint: disable=assignment-from-none

        dtm_resolution = 0.5
        if terrain_class_id is None or classification is None:
            classification = cloth_simulation_filtering(
                point_cloud.xyz(), classification_threshold=0.1, resolution=dtm_resolution, rigidness=2, iterations=500
            )
            terrain_class_id = 0

        has_terrain_points = (classification == terrain_class_id).sum() > 0
        if has_terrain_points:
            terrain_xyz = point_cloud.xyz()[classification == terrain_class_id]

            dtm, dtm_offset = create_digital_terrain_model(
                terrain_xyz, grid_resolution=dtm_resolution, k=500, voxel_size=0.05, p=2
            )

            z_values = distance_to_dtm(point_cloud.xyz(), dtm, dtm_offset, dtm_resolution=dtm_resolution)
        else:
            z_values = point_cloud.xyz()[:, 2]

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        tree_heights: List[TreeHeight] = []
        for instance_id in unique_instance_ids:
            instance_mask = point_cloud["instance_id"] == instance_id
            if has_terrain_points:
                tree_height = z_values[instance_mask].max()
            else:
                tree_height = z_values[instance_mask].max() - z_values[instance_mask].min()
            tree_heights.append({"TreeID": instance_id, "Height [m]": tree_height})

        return tree_heights

    def _get_dbhs(self, point_cloud: PointCloud, file_id: str) -> List[DBH]:  # pylint: disable=unused-argument
        """
        Retrieves DBH values for the given default. By default an empty list is returned, indicating that the dataset
        does not contains DBH measurements. If the dataset contains the DBH measurements, this method should be
        overwritten in the subclass to return the actual DBH values.

        Args:
            point_cloud: Point cloud for which to retrieve the DBH values.
            file_id: ID / name of the point cloud file.

        Returns:
            List of DBHs.
        """

        return []

    @staticmethod
    def _compute_distribution_stats(
        values: npt.NDArray, min_value: float, max_value: float, interval: float
    ) -> Tuple[Dict[str, float], List[HistogramEntry]]:
        num_bins = int((max_value - min_value) / max_value)

        summary_statistics = {
            "Mean": values.mean(),
            "Min": values.min(),
            "Max": values.max(),
            "Std": values.std(),
        }

        values = values[np.isfinite(values)]
        if (values < min_value).any():
            raise ValueError(f"Encountered values smaller than min_value: {values[values < min_value]}")
        if (values > max_value).any():
            raise ValueError(f"Encountered values larger than max_value: {values[values > max_value]}")

        binned_values = np.floor((values - min_value) / interval).astype(np.int64)

        bincounts = np.bincount(binned_values, minlength=num_bins)

        histogram: List[HistogramEntry] = []

        for idx in range(num_bins):
            start = min_value + idx * interval
            end = start + interval
            count = bincounts[idx]

            histogram.append({"Start": start, "End": end, "Count": count})

        return summary_statistics, histogram

    def compute_tree_height_distribution(self, point_cloud: PointCloud, file_id: str) -> None:
        """
        Computes the distribution of tree heights (mean, minium, maximum, standard deviation, histogram). If the dataset
        contains tree height measurements, those values are used. Otherwise, the tree heights are computed from the
        point clouds based on the instance labels. The histogram is stored in a file named
        :code:`<point cloud name>_tree_height_dist.csv` in the :code:`metadata` folder. The other statistics are
        stored in a file named :code:`<point cloud name>_tree_height_stats.csv` in the :code:`metadata`
        folder. The individual tree heights are stored in a file named :code:`<point cloud name>_tree_heights.csv` in
        the :code:`metadata` folder.
        """

        tree_heights_list = self._get_tree_heights(point_cloud, file_id)
        tree_heights = np.array([x["Height [m]"] for x in tree_heights_list])

        summary_stats, distribution = self._compute_distribution_stats(
            tree_heights, min_value=0, max_value=self._tree_height_dist_max, interval=self._tree_height_dist_interval
        )

        file_path = self._metadata_dir / f"{file_id}_tree_heights.csv"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(tree_heights_list).to_csv(file_path, index=False)

        pd.DataFrame([summary_stats]).to_csv(self._metadata_dir / f"{file_id}_tree_height_stats.csv", index=False)
        pd.DataFrame(distribution).to_csv(self._metadata_dir / f"{file_id}_tree_height_dist.csv", index=False)

    def compute_dbh_distribution(self, point_cloud: PointCloud, file_id: str) -> None:
        """
        Computes the distribution of trunk diameters at breast height (DBH), if the dataset contains DBH
        measurements (mean, minimum, maximum, standard deviation, histogram). The histogram is stored in a file named
        :code:`<point cloud name>_dbh_dist.csv` in the :code:`metadata` folder. The other statistics are stored in a
        file named :code:`<point cloud name>_dbh_stats.csv` in the :code:`metadata` folder.
        """

        dbhs_list = self._get_dbhs(point_cloud, file_id)

        if len(dbhs_list) == 0:
            return

        dbhs = np.array([x["DBH [m]"] for x in dbhs_list])

        summary_stats, distribution = self._compute_distribution_stats(
            dbhs, min_value=0, max_value=self._dbh_dist_max, interval=self._dbh_dist_interval
        )

        file_path = self._metadata_dir / f"{file_id}_dbhs.csv"
        file_path.parent.mkdir(exist_ok=True, parents=True)
        pd.DataFrame(dbhs_list).to_csv(self._metadata_dir / f"{file_id}_dbhs.csv", index=False)

        pd.DataFrame([summary_stats]).to_csv(self._metadata_dir / f"{file_id}_dbh_stats.csv", index=False)
        pd.DataFrame(distribution).to_csv(self._metadata_dir / f"{file_id}_dbh_dist.csv", index=False)

    def compute_dataset_statistics(self, point_cloud: PointCloud, file_name: str) -> None:
        """
        Computes the following descriptive statistics of the point cloud: point count, point density, and number of
        trees.
        """

        num_points = len(point_cloud)
        point_density = self.compute_point_density(point_cloud)
        point_spacing = self.compute_point_spacing(point_cloud)

        unique_instance_ids = np.unique(point_cloud["instance_id"])
        unique_instance_ids = unique_instance_ids[unique_instance_ids != 0]
        num_trees = len(unique_instance_ids)

        pd.DataFrame(
            [[num_points, point_density, *point_spacing.values(), num_trees]],
            columns=["NumPoints", "PointDensity", *[f"PointSpacing{key}" for key in point_spacing], "NumTrees"],
        ).to_csv(self._metadata_dir / f"{file_name}_stats.csv", index=False)

    def compute_point_density(self, point_cloud: PointCloud) -> float:
        """
        Computes the point density of the point clouds. For this purpose, the point clouds are divided into 2D tiles
        with a width of :code:`point_density_tile_width`. The outermost tiles are discarded and the point density is
        then computed by counting the number of points within each remaining tile and dividing it by the total area
        of the tiles. The point density of each point cloud is stored in a file named
        :code:`<point cloud name>_point_density.csv` in the :code:`metadata` folder.

        Returns:
            Average point density.
        """

        xy = point_cloud[["x", "y"]].to_numpy()
        xy_min = xy.min(axis=0)
        tile_indices = np.floor((xy - xy_min) / self._point_density_tile_width)

        unique_tile_indices, point_counts = np.unique(tile_indices, return_counts=True, axis=0)

        min_indices = unique_tile_indices.min(axis=0)
        max_indices = unique_tile_indices.max(axis=0)

        inner_tiles = np.logical_and(
            (unique_tile_indices > min_indices).all(axis=1), (unique_tile_indices < max_indices).all(axis=1)
        )

        average_density = point_counts[inner_tiles].mean() / (self._point_density_tile_width**2)

        return average_density

    def compute_point_spacing(self, point_cloud: PointCloud) -> Dict[str, float]:
        """
        Computes statistics on the point spacing (the distance of a point to its nearest neighbor).

        Returns:
            Mean, minimum, maximum, and standard deviation of the point spacing.
        """

        kd_tree = KDTree(point_cloud.xyz())
        neighbor_dists, _ = kd_tree.query(point_cloud.xyz(), k=[2])
        neighbor_dists = cast(np.ndarray, neighbor_dists)

        summary_statistics = {
            "Mean": neighbor_dists.mean(),
            "Min": neighbor_dists.min(),
            "Max": neighbor_dists.max(),
            "Std": neighbor_dists.std(),
        }

        return summary_statistics
