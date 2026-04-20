"""Script to export the data characterization results."""

from pathlib import Path

import fire
import inflection
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


def export_stand_description(
    stand_description_file: str, output_folder: str
):  # pylint: disable=too-many-locals, too-many-statements
    """
    Exports formatted stand description table.

    Args:
        stand_description_file: Path of the stand description table in Excel format.
        output_folder: Output folder.
    """

    output_folder_path = Path(output_folder)

    stand_description = pd.read_excel(stand_description_file)

    stand_description_export = stand_description.copy()

    forest_semantic_mask = stand_description_export["Dataset"] == "ForestSemantic"
    stand_description_export.loc[forest_semantic_mask, "File"] = (
        stand_description_export.loc[forest_semantic_mask, "File"].str.replace("_", " ").str.lower()
    )

    forest_3d_mask = stand_description_export["Dataset"].isin(["Forest3D"])
    stand_description_export.loc[forest_3d_mask, "File"] = "-"

    for_instance_v1_mask = stand_description_export["Dataset"] == "ForInstanceV1"
    stand_description_export.loc[for_instance_v1_mask, "File"] = stand_description_export.loc[
        for_instance_v1_mask, "File"
    ].str.replace("/", ", ")
    stand_description_export.loc[for_instance_v1_mask, "File"] = stand_description_export.loc[
        for_instance_v1_mask, "File"
    ].str.replace("_annotated", "")
    stand_description_export.loc[for_instance_v1_mask, "File"] = stand_description_export.loc[
        for_instance_v1_mask, "File"
    ].str.replace("_", " ")

    for_instance_v2_mask = stand_description_export["Dataset"] == "ForInstanceV2"
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("test_data/", "")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("_annotated_test", ", test")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("NIBIO2_NIBIO2", "NIBIO2,")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("NIBIO_MLS_MLS", "NIBIO MLS,")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("plot", "plot ")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("_", " ")

    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("NIBIO MLS, burumPlot 2 panoptic test", "NIBIO MLS, burum2, test")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("BlueCat RN merged trees test", "BlueCat, test")
    stand_description_export.loc[for_instance_v2_mask, "File"] = stand_description_export.loc[
        for_instance_v2_mask, "File"
    ].str.replace("Yuchen 2023 dls merged 230209 panoptic test", "Yuchen, test")

    nibio_2_mask = stand_description_export["File"].str.startswith("NIBIO2")
    stand_description_export.loc[nibio_2_mask, "File"] = stand_description_export.loc[nibio_2_mask, "File"].str.replace(
        ", test", ""
    )

    wytham_woods_mask = stand_description_export["Dataset"] == "Cherlet"
    stand_description_export.loc[wytham_woods_mask, "Dataset"] = "Wytham Woods"
    stand_description_export.loc[wytham_woods_mask, "File"] = "test"

    # exclude duplicate plots that are included in FOR-instance V2 and NIBIO MLS (we use the FOR-instance V2 version)
    for plot_name in ["plot56", "plot57", "plot82", "plot107"]:
        nibio_exclude_duplicate_plots_mask = np.logical_not(
            np.logical_and(
                stand_description_export["File"].str.contains(plot_name),
                stand_description_export["Dataset"] == "NIBIO_MLS",
            )
        )

        stand_description_export = stand_description_export[nibio_exclude_duplicate_plots_mask].copy()

    laut_x_mask = stand_description_export["Dataset"] == "LAUTx"
    stand_description_export.loc[laut_x_mask, "File"] = stand_description_export.loc[laut_x_mask, "File"].str.replace(
        "p", "plot "
    )

    nibio_mls_mask = stand_description_export["Dataset"] == "NIBIO_MLS"
    stand_description_export.loc[nibio_mls_mask, "File"] = stand_description_export.loc[
        nibio_mls_mask, "File"
    ].str.replace("test/plot", "plot ")
    stand_description_export.loc[nibio_mls_mask, "File"] = stand_description_export.loc[
        nibio_mls_mask, "File"
    ].str.replace("_tile_-25_-25", ", test")

    benchmarking_mask = stand_description_export["Dataset"].isin(
        ["Litchfield", "Ofental", "RobsonCreek", "WythamWoodsBenchmarking"]
    )
    stand_description_export.loc[benchmarking_mask, "File"] = "test"

    stand_description_export["File"] = stand_description_export["File"].str.replace("_", r"\_")

    # replace categories by Latex commands to create icons
    stand_description_export["Season"] = stand_description_export["Season"].str.replace(
        "leaf-on", "\\includesvg[height=0.7em]{icons/leaf-alt.svg}"
    )
    stand_description_export["Season"] = stand_description_export["Season"].str.replace("leaf-off", "")

    stand_description_export["ForestType"] = stand_description_export["ForestType"].str.replace(
        "coniferous", "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=1em]{icons/tree-green-3.svg}}"
    )
    stand_description_export["ForestType"] = stand_description_export["ForestType"].str.replace(
        "deciduous", "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=1em]{icons/tree-alt.svg}}"
    )
    stand_description_export["ForestType"] = stand_description_export["ForestType"].str.replace(
        "mixed",
        "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=1em]{icons/tree-green-3.svg}"
        + "\\includesvg[height=1em]{icons/tree-alt.svg}}",
    )
    stand_description_export["ForestType"] = stand_description_export["ForestType"].str.replace(
        "tropical", "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=1.1em]{icons/palm-tree-green.svg}}"
    )

    stand_description_export["Stratification"] = stand_description_export["Stratification"].str.replace(
        "single-layered", "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=1em]{icons/tree-green-1.svg}}"
    )
    stand_description_export["Stratification"] = stand_description_export["Stratification"].str.replace(
        "two-layered",
        "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=0.8em]{icons/tree-green-2.svg}"
        + "\\includesvg[height=1em]{icons/tree-green-2.svg}}",
    )
    stand_description_export["Stratification"] = stand_description_export["Stratification"].str.replace(
        "selection forest like",
        "\\raisebox{-0.2em}[0pt][0pt]{\\includesvg[height=0.6em]{icons/tree-green-3.svg}"
        + "\\includesvg[height=0.8em]{icons/tree-green-3.svg}\\includesvg[height=1em]{icons/tree-green-3.svg}}",
    )

    stand_description_export["Understorey"] = stand_description_export["Understorey"].str.replace("absent", "")
    stand_description_export["Understorey"] = stand_description_export["Understorey"].str.replace(
        "sparse", "\\raisebox{-0.1em}[0pt][0pt]{\\includesvg[height=0.8em]{icons/sapling-green-1.svg}}"
    )
    stand_description_export["Understorey"] = stand_description_export["Understorey"].str.replace(
        "moderate",
        "\\raisebox{-0.1em}[0pt][0pt]{\\includesvg[height=0.8em]{icons/sapling-green-2.svg}"
        + "\\includesvg[height=0.8em]{icons/sapling-green-2.svg}}",
    )
    stand_description_export["Understorey"] = stand_description_export["Understorey"].str.replace(
        "dense",
        "\\raisebox{-0.1em}[0pt][0pt]{\\includesvg[height=0.8em]{icons/sapling-green-3.svg}"
        + "\\includesvg[height=0.8em]{icons/sapling-green-3.svg}\\includesvg[height=0.8em]{icons/sapling-green-3.svg}}",
    )

    stand_description_export["StandDevelopmentStage"] = stand_description_export["StandDevelopmentStage"].str.replace(
        "pole stand", "\\circlesS"
    )
    stand_description_export["StandDevelopmentStage"] = stand_description_export["StandDevelopmentStage"].str.replace(
        "timber stand", "\\circlesM"
    )
    stand_description_export["StandDevelopmentStage"] = stand_description_export["StandDevelopmentStage"].str.replace(
        "overmature stand", "\\circlesXL"
    )
    stand_description_export["StandDevelopmentStage"] = stand_description_export["StandDevelopmentStage"].str.replace(
        "mature stand", "\\circlesL"
    )

    stand_description_export["Canopy"] = stand_description_export["Canopy"].str.replace("with", "w.")
    stand_description_export["Sensor"] = stand_description_export["Sensor"].str.replace(
        "GeoSLAM ZEB Horizon", "GeoSLAM ZEB"
    )
    stand_description_export["Sensor"] = stand_description_export["Sensor"].str.replace("MiniVUX", "miniVUX")

    country_codes = {
        "Austria": "AUT",
        "Australia": "AUS",
        "Czech Republic": "CZE",
        "Finland": "FIN",
        "French Guiana": "GUF",
        "Germany": "DEU",
        "New Zealand": "NZL",
        "Norway": "NOR",
        "United Kingdom": "GBR",
    }

    for country_name, country_code in country_codes.items():
        stand_description_export["Country"] = stand_description_export["Country"].str.replace(
            country_name, country_code
        )

    datset_names = {
        "NIBIO_MLS": "NIBIO MLS",
        "WythamWoodsBenchmarking": "Wytham Woods",
        "ForInstanceV1": "FOR-instance V1",
        "ForInstanceV2": "FOR-instance V2",
        "Forest3D": "3D Forest",
    }

    for old_dataset_name, new_dataset_name in datset_names.items():
        stand_description_export["Dataset"] = stand_description_export["Dataset"].str.replace(
            old_dataset_name, new_dataset_name
        )

    # sort table entries by dataset and plot name
    file_sorting_names = []

    for file_name in stand_description_export["File"].to_numpy():
        if "plot" in file_name:
            if file_name.endswith(", test"):
                plot_number = int(file_name.removesuffix(", test").split(" ")[-1])
                file_name = " ".join(file_name.removesuffix(", test").split(" ")[:-1]) + f"{plot_number:03d}"
            else:
                plot_number = int(file_name.split(" ")[-1])
                file_name = " ".join(file_name.split(" ")[:-1]) + f"{plot_number:03d}"
        file_sorting_names.append(file_name)

    stand_description_export["FileSortingName"] = file_sorting_names
    stand_description_export = stand_description_export.sort_values(
        by=["Dataset", "FileSortingName"], ascending=[True, True]
    )
    stand_description_export.drop(
        [
            "FileSortingName",
            "MainCanopyCrownCover",
            "TSDI",
            "z_p05_m",
            "z_p25_m",
            "z_p50_m",
            "z_p75_m",
            "z_p95_m",
            "h_p05_m",
            "h_p25_m",
            "h_p50_m",
            "h_p75_m",
            "h_p95_m",
        ],
        axis=1,
        inplace=True,
    )

    stand_description_export["PlotArea"] = np.round(stand_description_export["PlotArea"], 0).astype(np.int32)
    stand_description_export["PointDensity"] = np.round(stand_description_export["PointDensity"], 1)
    stand_description_export["TreesPerHa"] = np.round(stand_description_export["TreesPerHa"], 1)
    stand_description_export["MaxTreeHeight"] = np.round(stand_description_export["MaxTreeHeight"], 1)
    stand_description_export["MainCanopyCrownCover_rel"] = np.round(
        stand_description_export["MainCanopyCrownCover_rel"], 1
    )
    stand_description_export["ShannonH"] = np.round(stand_description_export["ShannonH"], 2)
    stand_description_export["PielouJ"] = np.round(stand_description_export["PielouJ"], 2)

    column_renaming = {
        "Season": "Phenology",
        "Canopy": "CanopyStructure",
        "TreesPerHa": "TreeDensity",
        "MainCanopyCrownCover_rel": "MainCanopyCrownCover",
        "MaxTreeHeight": "TopTreeHeight",
        "ShannonH": "ShannonEntropy",
        "PielouJ": "PielouEvenness",
    }

    stand_description_export.rename(column_renaming, axis=1, inplace=True)

    assert len(stand_description_export) == 55

    stand_description_export.to_csv(output_folder_path / "stand_description.csv", sep=";", index=False)


def export_geographical_data_distribution(
    stand_description_file: str, output_folder: str
):  # pylint: disable=too-many-locals
    """
    Exports geographical data distribution.

    Args:
        stand_description_file: Path of the stand description table in CSV format. Must be the already formatted and
            filtered table created by :code:``.
        output_folder: Output folder.
    """
    stand_description = pd.read_csv(stand_description_file, sep=";")

    european_countries = ["NOR", "AUT", "DEU", "FIN", "CZE", "GBR"]
    non_european_countries = ["AUS", "NZL", "GUF"]
    scandinavian_countries = ["NOR", "FIN"]

    european_mask = stand_description["Country"].isin(european_countries)
    non_european_mask = stand_description["Country"].isin(non_european_countries)
    scandinavian_mask = stand_description["Country"].isin(scandinavian_countries)

    european_plots = european_mask.sum()
    non_european_plots = non_european_mask.sum()
    scandinavian_plots = scandinavian_mask.sum()

    total_plots = len(stand_description)

    assert european_plots + non_european_plots == total_plots

    geographical_distribution = []

    geographical_distribution.extend(
        [
            {
                "Variable": "PlotCount",
                "European": european_plots,
                "NonEuropean": non_european_plots,
                "Scandinavian": scandinavian_plots,
            },
            {
                "Variable": "PlotPercentage",
                "European": european_plots / total_plots,
                "NonEuropean": non_european_plots / total_plots,
                "Scandinavian": scandinavian_plots / european_plots,
            },
        ]
    )

    european_plot_area = stand_description.loc[european_mask, "PlotArea"].sum()
    non_european_plot_area = stand_description.loc[non_european_mask, "PlotArea"].sum()
    scandinavian_plot_area = stand_description.loc[scandinavian_mask, "PlotArea"].sum()

    total_plot_area = stand_description["PlotArea"].sum()

    assert european_plot_area + non_european_plot_area == total_plot_area

    geographical_distribution.extend(
        [
            {
                "Variable": "PlotArea",
                "European": european_plot_area,
                "NonEuropean": non_european_plot_area,
                "Scandinavian": scandinavian_plot_area,
            },
            {
                "Variable": "PlotAreaPercentage",
                "European": european_plot_area / total_plot_area,
                "NonEuropean": non_european_plot_area / total_plot_area,
                "Scandinavian": scandinavian_plot_area / european_plot_area,
            },
        ]
    )
    geographical_distribution_df = pd.DataFrame(geographical_distribution)

    print(geographical_distribution_df)

    geographical_distribution_df.to_csv(Path(output_folder) / "geographical_distribution.csv", index=False, sep=";")


def export_data_distribution(stand_description_file: str, output_folder: str):  # pylint: disable=too-many-locals
    """
    Exports data to plot the data distribution with respect to the data characteristics.

    Args:
        stand_description_file: Path of the stand description table in Excel format.
        output_folder: Output folder.
    """

    output_folder_path = Path(output_folder)

    stand_description = pd.read_excel(stand_description_file)

    # discard plots included in FOR-instance V2 dataset
    for plot_name in ["plot56", "plot57", "plot82", "plot107"]:
        nibio_exclude_duplicate_plots_mask = np.logical_not(
            np.logical_and(
                stand_description["File"].str.contains(plot_name), stand_description["Dataset"] == "NIBIO_MLS"
            )
        )
        stand_description = stand_description[nibio_exclude_duplicate_plots_mask].copy()

    assert len(stand_description) == 55

    variable_renaming = {
        "Season": "Phenology",
        "Canopy": "CanopyStructure",
        "TreesPerHa": "TreeDensity",
        "MainCanopyCrownCover_rel": "MainCanopyCrownCover",
        "MaxTreeHeight": "TopTreeHeight",
        "ShannonH": "ShannonEntropy",
        "PielouJ": "PielouEvenness",
    }

    for variable in [
        "Platform",
        "ForestType",
        "StandDevelopmentStage",
        "Canopy",
        "Stratification",
        "Understorey",
        "Season",
    ]:
        categories, plot_counts = np.unique(
            stand_description[[variable]].to_numpy().astype(str), axis=0, return_counts=True
        )

        categories = categories.flatten()
        tree_counts = []
        plot_areas = []
        for x in categories:
            tree_counts.append(stand_description.loc[stand_description[variable] == x, "NTrees"].sum())
            plot_areas.append(stand_description.loc[stand_description[variable] == x, "PlotArea"].sum() / 10000)

        if variable == "Stratification":
            categories = np.array([x.replace("selection forest like", "selection-forest-like") for x in categories])

        df = pd.DataFrame(
            {
                "Category": categories.flatten(),
                "PlotCount": plot_counts,
                "TreeCount": tree_counts,
                "PlotArea": plot_areas,
            }
        )

        df["PlotPercentage"] = df["PlotCount"] / df["PlotCount"].sum()
        df["TreePercentage"] = df["TreeCount"] / df["TreeCount"].sum()
        df["AreaPercentage"] = df["PlotArea"] / df["PlotArea"].sum()

        file_output_folder = output_folder_path / "data_distribution/barcharts"
        file_output_folder.mkdir(parents=True, exist_ok=True)
        variable = variable_renaming.get(variable, variable)

        df.to_csv(
            file_output_folder / f"distribution_{inflection.underscore(variable)}.csv",
            sep=";",
            index=False,
        )

    for variable, bin_width in [
        ("PlotArea", 0.05),
        ("PointDensity", 5000),
        ("TreesPerHa", 250),
        ("MaxTreeHeight", 5),
        ("MainCanopyCrownCover_rel", 10),
        ("ShannonH", 0.2),
        ("PielouJ", 0.05),
    ]:
        values = stand_description[[variable]].to_numpy().flatten()

        if variable == "PlotArea":
            values = values / 10000

        kernel = gaussian_kde(values)

        positions = np.linspace(0, values.max(), 10)

        estimated_density_values = kernel(positions)

        file_output_folder = output_folder_path / "data_distribution/kde_linecharts"
        file_output_folder.mkdir(parents=True, exist_ok=True)

        variable = variable_renaming.get(variable, variable)

        df = pd.DataFrame({"Value": positions, "Density": estimated_density_values})
        df.to_csv(file_output_folder / f"distribution_{inflection.underscore(variable)}_kde.csv", sep=";", index=False)

        start_value = 0
        end_value = np.ceil(values.max() / bin_width).astype(np.int64)

        if end_value == values.max() / bin_width:
            end_value += 1

        bin_indices = (np.floor(values / bin_width) - start_value).astype(np.int64)

        counts = np.bincount(bin_indices, minlength=end_value - start_value)

        filled_bin_values = np.arange(len(counts), dtype=np.float64) * bin_width + start_value + bin_width / 2

        file_output_folder = output_folder_path / "data_distribution/histograms"
        file_output_folder.mkdir(parents=True, exist_ok=True)

        df = pd.DataFrame({"Value": filled_bin_values, "PlotCount": counts})
        df.to_csv(file_output_folder / f"distribution_{inflection.underscore(variable)}.csv", sep=";", index=False)


def export_pairwise_data_distribution(
    stand_description_file: str, output_folder: str
):  # pylint: disable=too-many-locals
    """
    Exports data to plot the pairwise correlations between data characteristics.

    Args:
        stand_description_file: Path of the stand description table in Excel format.
        output_folder: Output folder.
    """

    output_folder_path = Path(output_folder)

    stand_description = pd.read_excel(stand_description_file)

    variable_renaming = {
        "Season": "Phenology",
        "TreesPerHa": "TreeDensity",
        "MaxTreeHeight": "TopTreeHeight",
        "MainCanopyCrownCover_rel": "CanopyCover",
        "ShannonH": "ShannonEntropy",
        "PielouJ": "PielouEvenness",
    }

    # export data for pairwise boxplots between data acquisition properties/qualitative stand descriptors and
    # quantitative stand descriptors/structural indices
    for grouping in [
        "Platform",
        "Season",
        "ForestType",
        "StandDevelopmentStage",
        "Stratification",
        "Canopy",
        "Understorey",
    ]:

        group_labels = stand_description[grouping].to_numpy().flatten()
        groups = np.unique(group_labels)

        for group in groups:
            group_mask = group_labels == group

            boxplot_data = {}

            for variable in [
                "PlotArea",
                "PointDensity",
                "TreesPerHa",
                "MaxTreeHeight",
                "MainCanopyCrownCover_rel",
                "ShannonH",
                "PielouJ",
            ]:
                boxplot_data[variable] = stand_description[[variable]].to_numpy().flatten()[group_mask]

            boxplot_data["PlotArea"] = boxplot_data["PlotArea"] / 10000

            df = pd.DataFrame(boxplot_data)
            df.rename(variable_renaming, axis=1, inplace=True)

            file_output_folder = output_folder_path / "data_distribution/pairwise_boxplots"
            file_output_folder.mkdir(parents=True, exist_ok=True)

            df.to_csv(
                file_output_folder
                / (
                    f"distribution_{inflection.underscore(variable_renaming.get(grouping, grouping)).lower()}_"
                    + f"{group.lower().replace(' ', '_')}_boxplot.csv"
                ),
                sep=";",
                index=False,
            )

        # export data for pairwise barcharts between data acquisition properties/qualitative stand descriptors
        for variable in [
            "Platform",
            "Season",
            "ForestType",
            "StandDevelopmentStage",
            "Stratification",
            "Canopy",
            "Understorey",
        ]:
            barchart_data = {}

            if variable == grouping:
                continue

            variable_values = stand_description[[variable]].to_numpy().astype(str).flatten()
            unique_values = np.unique(variable_values)
            barchart_data["Category"] = unique_values

            for group in groups:
                group_mask = group_labels == group
                plot_counts = []

                for value in unique_values:
                    plot_count = (variable_values[group_mask] == value).sum()
                    plot_counts.append(plot_count)
                barchart_data[f"PlotCount{inflection.camelize(group.replace(' ', '_').replace('-', '_'))}"] = (
                    plot_counts  # type: ignore[assignment]
                )

            if variable == "Stratification":
                barchart_data["Category"] = [  # type: ignore[assignment]
                    x.replace("selection forest like", "selection-forest-like") for x in barchart_data["Category"]
                ]

            df = pd.DataFrame(barchart_data)

            file_output_folder = output_folder_path / "data_distribution/pairwise_barcharts"
            file_output_folder.mkdir(parents=True, exist_ok=True)

            df.to_csv(
                file_output_folder
                / (
                    f"distribution_{inflection.underscore(variable_renaming.get(grouping, grouping)).lower()}_"
                    + f"{inflection.underscore(variable_renaming.get(variable, variable)).lower()}_barchart.csv"
                ),
                sep=";",
                index=False,
            )

    # export correlation matrix data for correlations between qualitative stand descriptors/structural indices
    numeric_variables = stand_description[
        ["PlotArea", "PointDensity", "TreesPerHa", "MaxTreeHeight", "MainCanopyCrownCover_rel", "ShannonH", "PielouJ"]
    ].to_numpy()
    correlation_coefficients = np.corrcoef(numeric_variables.T)

    x, y = np.meshgrid(np.arange(numeric_variables.shape[1]), np.arange(numeric_variables.shape[1]))

    correlation_matrix = np.column_stack((x.flatten(), y.flatten(), correlation_coefficients.flatten()))
    correlation_matrix_df = pd.DataFrame(correlation_matrix, columns=["x", "y", "corr"])
    correlation_matrix_df["x"] = correlation_matrix_df["x"].astype(int)
    correlation_matrix_df["y"] = correlation_matrix_df["y"].astype(int)
    correlation_matrix_df["corr"] = np.round(correlation_matrix_df["corr"], 2)

    correlation_matrix_df.to_csv(output_folder_path / "correlation_matrix.csv", index=False, sep=";")


fire.Fire(
    {
        "export_stand_description": export_stand_description,
        "export_geographical_data_distribution": export_geographical_data_distribution,
        "export_data_distribution": export_data_distribution,
        "export_pairwise_data_distribution": export_pairwise_data_distribution,
    }
)
