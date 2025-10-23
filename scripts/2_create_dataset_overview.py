"""Script for creating tables containing an overview of the dataset characteristics."""

import logging
import sys
from typing import List, Literal, Optional

import fire
import pandas as pd
from tree_seg_benchmark.datasets import (
    Dataset,
    ForInstanceV1Dataset,
    ForInstanceV2Dataset,
    ForestSemanticDataset,
    LautXDataset,
    LitchfieldDataset,
    NibioMlsDataset,
    OfentalDataset,
    RobsonCreekDataset,
    TreeLearnDataset,
    WythamWoodsDataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s:%(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

DatasetID = Literal[
    "ForInstanceV1",
    "ForInstanceV2",
    "ForestSemantic",
    "LAUTx",
    "Litchfield",
    "NIBIO_MLS",
    "Ofental",
    "RobsonCreek",
    "TreeLearn",
    "WythamWoodsBenchmarking",
    "WythamWoodsTreeLearn",
]


def create_dataset_overview(  # pylint: disable=too-many-branches
    output_dir: str, datasets: Optional[List[DatasetID]] = None
):
    """Creates tables containing an overview of the dataset characteristics."""

    if datasets is not None:
        if isinstance(datasets, str):
            datasets = [datasets]
        invalid_datasets = set(datasets).difference(
            [
                "ForInstanceV1",
                "ForInstanceV2",
                "ForestSemantic",
                "LAUTx",
                "Litchfield",
                "NIBIO_MLS",
                "Ofental",
                "RobsonCreek",
                "TreeLearn",
                "WythamWoodsBenchmarking",
                "WythamWoodsTreeLearn",
            ]
        )
        if len(invalid_datasets) > 0:
            raise ValueError(f"Invalid datasets: {invalid_datasets}.")

    datasets_list: List[Dataset] = []
    if datasets is None or "ForInstanceV1" in datasets:
        datasets_list.append(ForInstanceV1Dataset(output_dir))
    if datasets is None or "ForInstanceV2" in datasets:
        datasets_list.append(ForInstanceV2Dataset(output_dir))
    if datasets is None or "ForestSemantic" in datasets:
        datasets_list.append(ForestSemanticDataset(output_dir))
    if datasets is None or "LAUTx" in datasets:
        datasets_list.append(LautXDataset(output_dir))
    if datasets is None or "Litchfield" in datasets:
        datasets_list.append(LitchfieldDataset(output_dir))
    if datasets is None or "NIBIO_MLS" in datasets:
        datasets_list.append(NibioMlsDataset(output_dir))
    if datasets is None or "Ofental" in datasets:
        datasets_list.append(OfentalDataset(output_dir))
    if datasets is None or "RobsonCreek" in datasets:
        datasets_list.append(RobsonCreekDataset(output_dir))
    if datasets is None or "TreeLearn" in datasets:
        datasets_list.append(TreeLearnDataset(output_dir))
    if datasets is None or "WythamWoodsBenchmarking" in datasets:
        datasets_list.append(WythamWoodsDataset(output_dir, version="benchmarking"))
    if "WythamWoodsTreeLearn" in datasets:  # type: ignore[operator]
        datasets_list.append(WythamWoodsDataset(output_dir, version="tree_learn"))

    file_infos = []
    for dataset in datasets_list:
        dataset_name = dataset.__class__.name

        for file_info in dataset.metadata().values():
            logging.info("Process %s / % s", file_info["File"], dataset_name)

            file_info["Dataset"] = file_info.replace("_", r"\_")  # type: ignore[typeddict-unknown-key]
            file_info["File"] = file_info["File"].replace("_", r"\_")

            file_infos.append(file_info)

    dataset_infos_df = pd.DataFrame(file_infos)

    column_order = [
        "Dataset",
        "File",
        "Platform",
        "Sensor",
        "Season",
        "AcquisitionDate",
        "Season",
        "StandType",
        "DevelopmentStage",
        "Stratification",
        "CrownClosure",
        "CrownClosureRemark",
        "Understorey",
        "NumPoints",
        "PointDensity",
        "PointSpacingMean",
        "PointSpacingMin",
        "PointSpacingMax",
        "PointSpacingStd",
        "NumTrees",
        "TreeHeightMean",
        "TreeHeightMin",
        "TreeHeightMax",
        "TreeHeightStd",
        "DBHMean",
        "DBHMin",
        "DBHMax",
        "DBHStd",
    ]
    dataset_infos_df = dataset_infos_df[column_order]

    dataset_infos_df.to_csv("datasets.csv", index=False, sep=";")


if __name__ == "__main__":
    fire.Fire(create_dataset_overview)
