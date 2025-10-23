"""Script for downloading and preprocessing the evaluation datasets."""

import logging
from pathlib import Path
import sys
from typing import List, Literal, Optional

import fire
from tree_seg_benchmark.datasets import (
    Dataset,
    ForInstanceV1Dataset,
    ForInstanceV2Dataset,
    Forest3dDataset,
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
    "Forest3D",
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


def prepare_datasets(  # pylint: disable=too-many-branches
    output_dir: str,
    voxel_sizes: Optional[List[float]] = None,
    drop_unlabeled_points: bool = False,
    datasets: Optional[List[DatasetID]] = None,
    subset: Optional[str] = None,
):
    """
    Downloads and preprocesses the datasets.

    Args:
        output_dir: Path of the directory in which to store the datasets.
        voxel_sizes: Voxel sizes for creating downsampled versions of the datasets using voxel-based subsampling. If not
            specified, no downsampling is performed.
        drop_unlabeled_points: Whether unlabeled points should be removed from the point clouds. Defaults to
            :code:`False`.
        datasets: Datasets to prepare. If not specified, all available datasets are prepared.
    """
    if datasets is not None:
        if isinstance(datasets, str):
            datasets = [datasets]
        invalid_datasets = set(datasets).difference(
            [
                "ForInstanceV1",
                "ForInstanceV2",
                "Forest3D",
                "ForestSemantic",
                "LAUTx",
                "Litchfield",
                "Ofental",
                "NIBIO_MLS",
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
        datasets_list.append(
            ForInstanceV1Dataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if datasets is None or "ForInstanceV2" in datasets:
        datasets_list.append(
            ForInstanceV2Dataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if datasets is None or "Forest3D" in datasets:
        datasets_list.append(
            Forest3dDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
            )
        )
    if datasets is None or "ForestSemantic" in datasets:
        datasets_list.append(
            ForestSemanticDataset(
                output_dir, downsampling_voxel_sizes=voxel_sizes, drop_unlabeled_points=drop_unlabeled_points
            )
        )
    if datasets is None or "LAUTx" in datasets:
        datasets_list.append(
            LautXDataset(output_dir, downsampling_voxel_sizes=voxel_sizes, drop_unlabeled_points=drop_unlabeled_points)
        )
    if datasets is None or "Litchfield" in datasets:
        datasets_list.append(
            LitchfieldDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if datasets is None or "NIBIO_MLS" in datasets:
        datasets_list.append(
            NibioMlsDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if datasets is None or "Ofental" in datasets:
        datasets_list.append(
            OfentalDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if datasets is None or "RobsonCreek" in datasets:
        datasets_list.append(
            RobsonCreekDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if datasets is None or "TreeLearn" in datasets:
        datasets_list.append(
            TreeLearnDataset(
                output_dir, downsampling_voxel_sizes=voxel_sizes, drop_unlabeled_points=drop_unlabeled_points
            )
        )
    if datasets is None or "WythamWoodsBenchmarking" in datasets:
        datasets_list.append(
            WythamWoodsDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                version="benchmarking",
                subset=subset,  # type: ignore[arg-type]
            )
        )
    if "WythamWoodsTreeLearn" in datasets:  # type: ignore[operator]
        datasets_list.append(
            WythamWoodsDataset(
                output_dir,
                downsampling_voxel_sizes=voxel_sizes,
                drop_unlabeled_points=drop_unlabeled_points,
                version="tree_learn",
                subset=None,
            )
        )

    file_paths = []

    for dataset in datasets_list:
        dataset.prepare()
        file_paths.extend([str(file_path.relative_to(output_dir)) for _, file_path in dataset.files()])

    with open(Path(output_dir) / "input_files.txt", "w", encoding="utf-8") as file:
        for file_path in file_paths:
            file.write(f"{file_path}\n")


if __name__ == "__main__":
    fire.Fire(prepare_datasets)
