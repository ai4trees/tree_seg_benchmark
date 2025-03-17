"""NibioMlsDataset dataset."""

__all__ = ["NibioMlsDataset"]

import os
from pathlib import Path
from typing import List, Literal, Optional, Sequence, TypedDict, Tuple, Union

from pointtorch.io import download_file, unzip

from ._dataset import Dataset

DownloadFileInfo = TypedDict("DownloadFileInfo", {"name": str, "url": str, "Size": int})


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
        "Size": 1346283965,
    }

    _files = [
        {
            "ID": "train/burum2_tile_-75_0",
            "Size": 4771424,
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
            "Understorey": ""
        },
        {
            "ID": "train/burum2_tile_-75_-25",
            "Size": 1279763,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot56_tile_0_0",
            "Size": 9032603,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot56_tile_0_-25",
            "Size": 5260454,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot57_tile_0_0",
            "Size": 11677231,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot57_tile_0_-25",
            "Size": 8512064,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot67_tile_0_0",
            "Size": 35065714,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot67_tile_0_-25",
            "Size": 26380935,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot70_tile_0_0",
            "Size": 5666873,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot70_tile_0_-25",
            "Size": 3752740,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot71_tile_0_0",
            "Size": 41031050,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot71_tile_0_-25",
            "Size": 35688963,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot72_tile_0_0",
            "Size": 5840453,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot72_tile_0_-25",
            "Size": 5838079,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot73_tile_0_0",
            "Size": 34658867,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot73_tile_0_-25",
            "Size": 18332562,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot82_tile_0_0",
            "Size": 1593224,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot82_tile_0_-25",
            "Size": 1326803,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot83_tile_0_0",
            "Size": 3437564,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot83_tile_0_-25",
            "Size": 2702017,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot84_tile_0_0",
            "Size": 44935598,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot84_tile_0_-25",
            "Size": 62530321,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot85_tile_0_0",
            "Size": 5930717,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot85_tile_0_-25",
            "Size": 2688471,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot86_tile_0_0",
            "Size": 4862954,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot86_tile_0_-25",
            "Size": 5617484,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot89_tile_0_0",
            "Size": 2662136,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot89_tile_0_-25",
            "Size": 2498957,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot104_tile_0_0",
            "Size": 4269192,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot104_tile_0_-25",
            "Size": 3173504,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot107_tile_0_0",
            "Size": 5007955,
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
            "Understorey": ""
        },
        {
            "ID": "train/plot107_tile_0_-25",
            "Size": 4942045,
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
            "Understorey": ""
        },
        {
            "ID": "val/burum2_tile_-100_0",
            "Size": 1691418,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot56_tile_-25_0",
            "Size": 8647238,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot57_tile_-25_0",
            "Size": 9821154,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot67_tile_-25_0",
            "Size": 37508685,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot70_tile_-25_0",
            "Size": 5924443,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot71_tile_-25_0",
            "Size": 39613859,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot72_tile_-25_0",
            "Size": 2696254,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot73_tile_-25_0",
            "Size": 30141762,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot82_tile_-25_0",
            "Size": 2035812,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot83_tile_-25_0",
            "Size": 7000596,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot84_tile_-25_0",
            "Size": 48062350,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot85_tile_-25_0",
            "Size": 4666585,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot86_tile_-25_0",
            "Size": 3499120,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot89_tile_-25_0",
            "Size": 2820673,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot104_tile_-25_0",
            "Size": 4366301,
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
            "Understorey": ""
        },
        {
            "ID": "val/plot107_tile_-25_0",
            "Size": 4909471,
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
            "Understorey": ""
        },
        {
            "ID": "test/burum2_tile_-100_-25",
            "Size": 439906,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Structure": "open",
            "Layers": "multi",
            "Species": "deciduous",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "",
            "DevelopmentStage": "",
            "Stratification": "",
            "CrownClosure": "",
            "CrownClosureRemark": "",
            "Understorey": ""
        },
        {
            "ID": "test/plot56_tile_-25_-25",
            "Size": 6798840,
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
            "Understorey": ""
        },
        {
            "ID": "test/plot57_tile_-25_-25",
            "Size": 6322758,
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
            "Understorey": ""
        },
        {
            "ID": "test/plot67_tile_-25_-25",
            "Size": 36997114,
            "Subset": "test",
            "Country": "Norway",
            "Platform": "PLS",
            "Sensor": "GeoSLAM ZEB Horizon",
            "Season": "leaf-on",
            "AcquisitionDate": "June 2022",
            "StandType": "coniferous",
            "DevelopmentStage": "timber stand",
            "Stratification": "",
            "CrownClosure": "open",
            "CrownClosureRemark": "",
            "Understorey": "moderate"
        },
        {
            "ID": "test/plot70_tile_-25_-25",
            "Size": 7019101,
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
            "Understorey": ""
        },
        {
            "ID": "test/plot71_tile_-25_-25",
            "Size": 43939242,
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
            "CrownClosureRemark": "",
            "Understorey": ""
        },
        {
            "ID": "test/plot72_tile_-25_-25",
            "Size": 4168559,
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
            "CrownClosureRemark": "",
            "Understorey": ""
        },
        {
            "ID": "test/plot73_tile_-25_-25",
            "Size": 24912984,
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
            "Understorey": "sparse"
        },
        {
            "ID": "test/plot82_tile_-25_-25",
            "Size": 2822889,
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
            "Understorey": "moderate"
        },
        {
            "ID": "test/plot83_tile_-25_-25",
            "Size": 5546149,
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
            "Understorey": "sparse"
        },
        {
            "ID": "test/plot84_tile_-25_-25",
            "Size": 53598736,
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
            "CrownClosureRemark": "with openings",
            "Understorey": "sparse"
        },
        {
            "ID": "test/plot85_tile_-25_-25",
            "Size": 2715564,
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
            "CrownClosureRemark": "",
            "Understorey": "moderate"
        },
        {
            "ID": "test/plot86_tile_-25_-25",
            "Size": 6299883,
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
            "Understorey": "moderate"
        },
        {
            "ID": "test/plot89_tile_-25_-25",
            "Size": 2437964,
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
            "Understorey": "sparse"
        },
        {
            "ID": "test/plot104_tile_-25_-25",
            "Size": 3703114,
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
            "CrownClosureRemark": "",
            "Understorey": ""
        },
        {
            "ID": "test/plot107_tile_-25_-25",
            "Size": 4336005,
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
            "CrownClosureRemark": "",
            "Understorey": ""
        },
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
            subset=subset,
            classification_column="label",
            columns_to_drop=["red", "green", "blue"],
            downsampling_voxel_sizes=downsampling_voxel_sizes,
        )

    def _download(self):
        """
        Downloads the dataset if it does not yet exist in the target directory.
        """
        if self.exists():
            return

        zip_file_path = self._tmp_dir / NibioMlsDataset._zip_file["name"]

        if not zip_file_path.exists() or os.path.getsize(zip_file_path) != NibioMlsDataset._zip_file["Size"]:
            download_file(
                NibioMlsDataset._zip_file["url"],
                zip_file_path,
                progress_bar_desc=f"Download {NibioMlsDataset.name} dataset",
            )

        target_files_exist = True

        for file in NibioMlsDataset._files:
            file_path = (self._tmp_dir / "NIBIO_MLS" / file["ID"]).with_suffix(".las")
            if not file_path.exists():
                target_files_exist = False
                break

        if not target_files_exist:
            unzip(zip_file_path, self._tmp_dir, progress_bar_desc=f"Unzip {NibioMlsDataset.name} dataset")

        # some of the file paths in NIBIO_MLS dataset start with an uppercase letter
        # to make all file paths consistent, we rename them to lowercase
        for file in NibioMlsDataset._files:
            lowercase_file_path = (self._tmp_dir / "NIBIO_MLS" / file["ID"]).with_suffix(".las")
            uppercase_file_path = (self._tmp_dir / "NIBIO_MLS" / file["ID"].replace("plot", "Plot")).with_suffix(".las")

            if uppercase_file_path.exists() and not lowercase_file_path.exists():
                os.rename(uppercase_file_path, lowercase_file_path)

    def _unprocessed_files(self) -> List[Tuple[str, Path]]:
        """
        Returns: IDs and paths of the files to preprocess.
        """

        return [
            (file["ID"], (self._tmp_dir / "NIBIO_MLS" / file["ID"]).with_suffix(".las"))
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
