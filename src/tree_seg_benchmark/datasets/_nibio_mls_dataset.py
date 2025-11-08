"""NibioMlsDataset dataset."""  # pylint: disable=too-many-lines

__all__ = ["NibioMlsDataset"]

import os
from pathlib import Path
from typing import List, Literal, Optional, Sequence, TypedDict, Tuple, Union

import numpy as np
from pointtorch import PointCloud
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
    | │   ├── test
    | │   │   ├── burum2_tile_-100_-25.laz
    | │   │   └── ...
    | │   └── ...
    | ├── downsampling
    | │   ├── test
    | │   │   ├── burum2_tile_-100_-25_downsampling_<voxel-size>_cm_indices.npy
    | │   │   └── ...
    | │   └── ...
    | └── metadata
    | │   ├── test
    | │   │   ├── burum2_tile_-100_-25_tree_heights.csv
    | │   │   └── ...
    | │   └── ...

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
        subset: Subset of the dataset to download: `"train"` | `"val"` | `"test"`. If set to :code:`None`, the entire
            dataset is downloaded.
    """

    name = "NIBIO_MLS"
    _zip_file: DownloadFileInfo = {
        "name": "NIBIO_MLS.zip",
        "url": "https://zenodo.org/records/12754726/files/NIBIO_MLS.zip?download=1",
        "size": 1346283965,
    }

    _files = {
        "train/burum2_tile_-75_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed, deciduous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/burum2_tile_-75_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed, deciduous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot56_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot56_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot57_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot57_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot67_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot67_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot70_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot70_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot71_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot71_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot72_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed, coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot72_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot73_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot73_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot82_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot82_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot83_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot83_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot84_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot84_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot85_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot85_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot86_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot86_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot89_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot89_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot104_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot104_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed, coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot107_tile_0_0": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "train/plot107_tile_0_-25": {
            "Subset": "train",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/burum2_tile_-100_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "deciduous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot56_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot57_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot67_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot70_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot71_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot72_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot73_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot82_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed, coniferous-dominated",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot83_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot84_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot85_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot86_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot89_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot104_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "val/plot107_tile_-25_0": {
            "Subset": "val",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": "",
        },
        "test/burum2_tile_-100_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "sparse",
        },
        "test/plot56_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "light",
            "CrownClosureRemark": "with gaps",
            "Understorey": "absent",
        },
        "test/plot57_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "absent",
        },
        "test/plot67_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "mature",
            "CrownClosure": "open",
            "CrownClosureRemark": "closed",
            "Understorey": "moderate",
        },
        "test/plot70_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "light",
            "CrownClosureRemark": "with openings",
            "Understorey": "absent",
        },
        "test/plot71_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with gaps",
            "Understorey": "absent",
        },
        "test/plot72_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "absent",
        },
        "test/plot73_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with gaps",
            "Understorey": "sparse",
        },
        "test/plot82_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with gaps",
            "Understorey": "moderate",
        },
        "test/plot83_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "sparse",
        },
        "test/plot84_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "timber stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with gaps",
            "Understorey": "sparse",
        },
        "test/plot85_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "timber stand",
            "Stratification": "selection-forest-like",
            "CrownClosure": "light",
            "CrownClosureRemark": "closed",
            "Understorey": "moderate",
        },
        "test/plot86_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "mixed",
            "DevelopmentStage": "pole stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with openings",
            "Understorey": "moderate",
        },
        "test/plot89_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "with gaps",
            "Understorey": "sparse",
        },
        "test/plot104_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "absent",
        },
        "test/plot107_tile_-25_-25": {
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "single-layered",
            "CrownClosure": "dense",
            "CrownClosureRemark": "closed",
            "Understorey": "absent",
        },
    }

    def __init__(
        self,
        data_dir: Union[str, Path],
        downsampling_voxel_sizes: Optional[Union[float, Sequence[float]]] = None,
        drop_unlabeled_points: bool = False,
        subset: Optional[Literal["train", "val", "test"]] = None,
    ):
        super().__init__(
            data_dir,
            instance_id_column="treeID",
            invalid_instance_id=0,
            subset=subset,
            classification_column="label",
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

        zip_file_path = self._tmp_dir / NibioMlsDataset._zip_file["name"]

        if not zip_file_path.exists() or os.path.getsize(zip_file_path) != NibioMlsDataset._zip_file["size"]:
            download_file(
                NibioMlsDataset._zip_file["url"],
                zip_file_path,
                progress_bar_desc=f"Download {NibioMlsDataset.name} dataset",
            )

        target_files_exist = True

        for file_id in NibioMlsDataset._files:
            file_path = (self._tmp_dir / "NIBIO_MLS" / file_id).with_suffix(".las")
            if not file_path.exists():
                target_files_exist = False
                break

        if not target_files_exist:
            unzip(zip_file_path, self._tmp_dir, progress_bar_desc=f"Unzip {NibioMlsDataset.name} dataset")

        # some of the file paths in NIBIO_MLS dataset start with an uppercase letter
        # to make all file paths consistent, we rename them to lowercase
        for file_id in NibioMlsDataset._files:
            lowercase_file_path = (self._tmp_dir / "NIBIO_MLS" / file_id).with_suffix(".las")
            uppercase_file_path = (self._tmp_dir / "NIBIO_MLS" / file_id.replace("plot", "Plot")).with_suffix(".las")

            if uppercase_file_path.exists() and not lowercase_file_path.exists():
                os.rename(uppercase_file_path, lowercase_file_path)

    def _initial_preprocessing_steps(  # pylint: disable=unused-argument]
        self, point_cloud: PointCloud, file_id: str
    ) -> PointCloud:
        """
        Removes tree instances with too few points.

        Args:
            point_cloud: Point cloud to preprocess.
            file_id: ID / name of the point cloud to preprocess.
        """

        instance_ids = point_cloud["treeID"]

        keep_mask = np.ones(len(point_cloud), dtype=bool)
        min_points_per_instance = 5000

        for instance_id in np.unique(instance_ids):
            if instance_id != self._invalid_instance_id:
                continue
            instance_mask = instance_ids == instance_id
            if instance_mask.sum() <= min_points_per_instance:
                keep_mask[instance_mask] = False

        point_cloud = point_cloud[keep_mask].copy()  # type: ignore[assignment]

        return point_cloud

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        return [
            (file_id, (self._tmp_dir / "NIBIO_MLS" / file_id).with_suffix(".las")) for file_id in NibioMlsDataset._files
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
