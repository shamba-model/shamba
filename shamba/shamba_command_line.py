#!/usr/bin/python
"""
### TERMS AND CONDITIONS ###
This software is provided under the University of Edinburgh's Open Technology By
downloading this software you accept the University of Edinburgh's Open Technology
terms and conditions.

These can be viewed here:
https://files.edinburgh-innovations.ed.ac.uk/ei-web/production/images/Small-holder-agriculture-mitigation-benefit-assessment-tool_Terms-and-Conditions-EI.pdf
"""

import csv
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tabulate import tabulate

from model.common import csv_handler, io_handler, data_handler

import model.climate as Climate
import model.crop_model as CropModel
import model.crop_params as CropParams
import model.emit as Emit
import model.soil_params as SoilParams
import model.tree_growth as TreeGrowth
import model.tree_model as TreeModel
import model.tree_params as TreeParams
from model import configuration
from model.common.calculate_emissions import get_location, handle_intervention
import model.common.constants as CONSTANTS

import model.soil_models.forward_soil_model as ForwardSoilModule
import model.soil_models.inverse_soil_model as InverseSoilModule
from model.soil_models.soil_model_types import SoilModelType
from model.monte_carlo import distribution_handler
from model.monte_carlo.runner import (
    run_monte_carlo,
    summarise_mc_results,
    write_mc_metadata,
    write_all_mc_summary_csv,
)
from model.model_validation import compare_model_measured_delta_soc, save_comparison_delta_soc

_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(_dir))


def print_crop_emissions(
    crop_base_emissions: np.ndarray,
    crop_project_emissions: np.ndarray,
    crop_difference_emissions: np.ndarray,
):
    table_data = [
        (year, base, proj, proj - base)
        for year, base, proj in zip(
            range(1, len(crop_base_emissions) + 1),
            crop_base_emissions,
            crop_project_emissions,
        )
    ]

    headers = ["Year", "Baseline Emissions", "Projected Emissions", "Difference"]
    table_title = "CROP EMISSIONS (t CO2)"

    print()  # Newline
    print()  # Newline
    print(table_title)
    print("=" * len(table_title))
    print(
        tabulate(
            table_data,
            headers=headers,
            floatfmt=".9f",
            numalign="center",
            tablefmt="fancy_grid",
        )
    )

    print()  # Newline
    print("Total crop difference: ", sum(crop_difference_emissions), " t CO2 ha^-1")
    print("Average crop difference: ", np.mean(crop_difference_emissions))


def print_emissions_table(
    base_emissions, project_emissions, difference, n_years, title
):
    """
    Print a tabular representation of emissions data.

    Args:
        base_emissions (list): List of baseline emissions values.
        project_emissions (list): List of projected emissions values.
        difference (list): List of emission differences.
        n_years (int): Number of years.
        title (str): Title of the emissions table.
    """
    table_data = [
        [
            i + 1,
            f"{base_emissions[i]:.2f}",
            f"{project_emissions[i]:.2f}",
            f"{difference[i]:.2f}",
        ]
        for i in range(n_years)
    ]

    headers = ["Year", "Baseline Emissions", "Projected Emissions", "Difference"]

    print()  # Newline
    print()  # Newline
    print(title)
    print("=" * len(title))
    print(
        tabulate(
            table_data,
            headers=headers,
            floatfmt=".9f",
            numalign="center",
            tablefmt="fancy_grid",
        )
    )
    print()  # Newline
    print(f"Total difference: {sum(difference):.2f}")
    print(f"Average difference: {np.mean(difference):.2f}")


def print_fire_emissions(
    fire_base_emissions, fire_project_emissions, fire_difference, n_years
):
    print_emissions_table(
        fire_base_emissions,
        fire_project_emissions,
        fire_difference,
        n_years,
        "FIRE EMISSIONS (t CO2)",
    )


def print_fertilizer_emissions(
    fertiliser_base_emissions,
    fertiliser_project_emissions,
    fertiliser_difference,
    n_years,
):
    print_emissions_table(
        fertiliser_base_emissions,
        fertiliser_project_emissions,
        fertiliser_difference,
        n_years,
        "FERTILISER EMISSIONS (t CO2)",
    )


def print_litter_emissions(
    litter_base_emissions, litter_project_emissions, litter_difference, n_years
):
    print_emissions_table(
        litter_base_emissions,
        litter_project_emissions,
        litter_difference,
        n_years,
        "LITTER EMISSIONS (t CO2)",
    )


def print_tree_emissions(
    tree_base_emissions, tree_project_emissions, tree_difference, n_years
):
    print_emissions_table(
        tree_base_emissions,
        tree_project_emissions,
        tree_difference,
        n_years,
        "TREE EMISSIONS (t CO2)",
    )


def print_soil_emissions(
    soil_base_emissions, soil_project_emissions, soil_difference, n_years
):
    print_emissions_table(
        soil_base_emissions,
        soil_project_emissions,
        soil_difference,
        n_years,
        "SOIL EMISSIONS (t CO2)",
    )


def print_total_emissions(
    emit_base_emissions, emit_project_emissions, emit_difference, n_years
):
    print_emissions_table(
        emit_base_emissions,
        emit_project_emissions,
        emit_difference,
        n_years,
        "TOTAL EMISSIONS (t CO2)",
    )


def print_tree_projects(tree_projects):
    for project in tree_projects:
        TreeModel.print_biomass(project)
        TreeModel.print_balance(project)


def save_tree_projects(tree_projects, plot_name):
    for i in range(len(tree_projects)):
        TreeModel.save(tree_projects[i], plot_name + f"_tree_proj{i + 1}.csv")


def plot_tree_projects(tree_projects, plot_name):
    for project_number, project in enumerate(tree_projects, start=1):
        TreeModel.plot_biomass(project, save_name=plot_name + f"_biomassPools_{project_number}.png")
        TreeModel.plot_balance(project, save_name=plot_name + f"_massBalance_{project_number}.png")

def plot_tree_projects_mc(tree_stocks, tree_balance, plot_name):
    for project_number, project in enumerate(tree_stocks.values(), start=1):
        TreeModel.plot_biomass_mc(
            project,
            save_name=plot_name + f"_biomassPools_{project_number}_mc.png",
        )
    for project_number, project in enumerate(tree_balance.values(), start=1):
       TreeModel.plot_balance_mc(project, save_name=plot_name + f"_mc_massBalance_{project_number}.png")


def print_tree_growths(tree_growths):
    for i in range(len(tree_growths)):
        TreeGrowth.print_to_stdout(tree_growths[i], label=f"growth{i+1}")


def save_tree_growths(tree_growths, plot_name):
    for i in range(len(tree_growths)):
        TreeGrowth.save(tree_growths[i], plot_name + f"_growth{i+1}.csv")


def save_crop_data(base_data, project_data, plot_name, model_type):
    for i, (base, project) in enumerate(zip(base_data, project_data), 1):
        base_filename = f"{plot_name}_{model_type}_base_{i}.csv"
        project_filename = f"{plot_name}_{model_type}_proj_{i}.csv"

        if model_type == "crop_model":
            CropModel.save(base, str(base_filename))
            CropModel.save(project, str(project_filename))
        elif model_type == "crop_params":
            CropParams.save(base, str(base_filename))
            CropParams.save(project, str(project_filename))


def get_repo_state() -> str:
    """Return the git commit SHAMBA ran from, for output provenance.

    Falls back to a plain-language "unknown" note if this isn't a git checkout
    or git isn't installed (e.g. inside some deployment images) — missing
    provenance shouldn't fail a run.
    """
    repo_dir = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, stderr=subprocess.DEVNULL
        ).decode().strip()
        # Untracked files are included, Gitignored files (caches, scratch output) are 
        # already excluded by git itself.
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo_dir, stderr=subprocess.DEVNULL
        ).decode()
        dirty_note = " (dirty — uncommitted changes present)" if status.strip() else ""
        return f"{commit}{dirty_note}"
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown (not running from a git checkout, or git is not available)"


def write_run_metadata(
    output_path: str, soil_model_type: SoilModelType, repo_state: str, monte_carlo: bool, climate_data_type: str, deficit_warning: str | None = None
) -> None:
    """Write a small plain-text record of which soil model and code version a run used.

    Written for every run (deterministic or Monte Carlo) so the output directory
    is self-describing without needing to know which arguments the CLI was
    invoked with, or which checkout produced it.
    """
    lines = [
        "SHAMBA run metadata",
        "=" * 40,
        f"Run timestamp : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"Soil model    : {soil_model_type.value}",
        f"Climate data  : {climate_data_type}",
        f"Repo commit   : {repo_state}",
        f"Monte Carlo   : {'yes — see mc_run_metadata.txt' if monte_carlo else 'no'}",
        f"Warnings      : {deficit_warning if deficit_warning else 'none'}",
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_emissions_csv(output_dir, n, st, data):
    output_file = output_dir / f"plot_{n+st}_emissions_all_pools_per_year.csv"

    # Define the header and data rows
    header = [
        "emit_base_emissions",
        "emit_project_emissions",
        "emit_difference",
        "soil_base",
        "soil_proj",
        "soil_difference",
        "tree_base",
        "tree_proj",
        "tree_difference",
        "fire_base",
        "fire_project",
        "fire_difference",
        "lit_base",
        "lit_proj",
        "litter_difference",
        "fert_base",
        "fert_proj",
        "fertiliser_difference",
        "crop_base",
        "crop_project",
        "crop_difference",
    ]

    # Write the CSV file
    with open(output_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        writer.writerows(zip(*data.values()))


def setup_project_directory(project_name, arguments):
    """
    Set up a new project directory with the required input files.

    Args:
    project_name (str): The name of the new project directory.

    Returns:
    str: Path to the newly created project directory.
    """

    # New project directory
    project_dir = os.path.join(configuration.PROJECT_DIR, project_name)

    # Input directory within the project directory
    input_dir = os.path.join(project_dir, "raw_input")

    # Create the project and input directories
    os.makedirs(input_dir, exist_ok=True)

    # List of files to copy
    files_to_copy = [
    ]

    optional_files_to_copy = [
        "climate.csv",
        "soil-info.csv",
        "project_allometry.py",
        "crop_params.csv",
        "tree_params.csv",
        "litter_params.csv",
        "biomass_pool_params.csv",
    ]

    if arguments.get("split-input-file-id") is not None:
        prefix = arguments["split-input-file-id"] 
        files_to_copy.append(str(prefix + "_plot_data.csv"))
        files_to_copy.append(str(prefix + "_mgmt_data.csv"))
        files_to_copy.append(str(prefix + "_tree_size_data.csv"))
        files_to_copy.append(str(prefix + "_climate_cover_data.csv")) # This file is needed for cover data, even if climate data comes from API.
    else:
        files_to_copy.append(arguments["input-file-name"])

    if arguments["n-samples"] and arguments["distribution-file-name"]:
        files_to_copy.append(arguments["distribution-file-name"])

    # Source directory (using an existing project as an example)
    source_dir = os.path.join(configuration.PROJECT_DIR, arguments["source-directory"])

    # Copy each file
    for file in files_to_copy:
        source_file = os.path.join(source_dir, file)
        dest_file = os.path.join(input_dir, file)
        if os.path.exists(source_file):
            try: 
                shutil.copy2(source_file, dest_file)
                print(f"Copied {file} to {dest_file}")
            except shutil.SameFileError:
                print(f"File {file} already in source directory")
                pass
        else:
            raise ValueError(f"File {file} does not exist. Please add it to the source directory.")

    # Copy each available optional file
    for file in optional_files_to_copy:
        source_file = os.path.join(source_dir, file)
        dest_file = os.path.join(input_dir, file)
        if os.path.exists(source_file):
            try: 
                shutil.copy2(source_file, dest_file)
                print(f"Copied {file} to {dest_file}")
            except shutil.SameFileError:
                print(f"File {file} already in source directory")
                pass
        else:
            print(f"Warning: Source file {source_file} does not exist, skipping...")


    print(f"Project setup complete. New project directory: {project_dir}")
    return project_dir, input_dir


def main(n, arguments):
    project_name = arguments["project-name"]

    # Create a new project directory
    configuration.SAVE_DIR, configuration.INPUT_DIR = setup_project_directory(project_name, arguments)

    # Get soil model
    soil_model_type = arguments["soil-model"]
    ForwardSoilModel = ForwardSoilModule.get_soil_model(soil_model_type)
    InverseSoilModel = InverseSoilModule.get_soil_model(soil_model_type)

    # specifiying output folder (this is overwritten by plot specific folders)
    configuration.OUTPUT_DIR = os.path.join(configuration.SAVE_DIR, "output")

    N_PROJ_COHORTS = arguments["n-proj-cohorts"]
    N_BASE_COHORTS = arguments["n-base-cohorts"]

    if arguments.get("input-file-name") is not None:
        file_path = os.path.join(configuration.INPUT_DIR, arguments["input-file-name"])
        scalar_input_data, tree_size_data, mgmt_input_data, cover_data = data_handler.expand_single_row_data_input(file_path)
        N_YEARS = int(np.atleast_1d(scalar_input_data["yrs_proj"])[0])
        vector_input_data = scalar_input_data | mgmt_input_data | tree_size_data | cover_data

    elif arguments.get("split-input-file-id") is not None:
        prefix = arguments["split-input-file-id"]
        scalar_input_data = data_handler.read_and_validate_timeseries_by_header(
            file_path=os.path.join(configuration.INPUT_DIR, f"{prefix}_plot_data.csv"),
            permitted_vector_lengths=[1],
            target_vector_length=1,
        )
        N_YEARS = int(np.atleast_1d(scalar_input_data["yrs_proj"])[0])
        # N_YEARS+1 is included for thinning and mortality arrays. Unlike other management
        # inputs (fire, fertiliser, etc.) which are interval-valued — one value per year —
        # thinning and mortality are point events that act on a specific biomass state.
        # The simulation passes through N_YEARS+1 states (initial state plus one after each
        # year of growth), so these arrays need N_YEARS+1 entries to cover every attachment
        # point: state_0 → [grow] → state_1 → ... → state_N_YEARS.
        mgmt_input_data = data_handler.read_and_validate_timeseries_by_header(
            file_path=os.path.join(configuration.INPUT_DIR, f"{prefix}_mgmt_data.csv"),
            permitted_vector_lengths=[1, N_YEARS, N_YEARS + 1],
            target_vector_length=N_YEARS,
        )
        tree_size_data = data_handler.read_and_validate_timeseries_by_header(
            file_path=os.path.join(configuration.INPUT_DIR, f"{prefix}_tree_size_data.csv"),
            permitted_vector_lengths=list(range(5, N_YEARS + 1)),
            target_vector_length=None,
        )
        vector_input_data = scalar_input_data | mgmt_input_data | tree_size_data
        # _climate_cover_data.csv always provides base_cover and proj_cover.
        # It may also contain climate data (temp, rain, evap/pet) regardless of use_climate_api,
        # since these are used as a fallback if the API is unavailable. The logic assumes
        # that the file either contains all climate data or none.
        climate_cover_data = data_handler.read_and_validate_timeseries_by_header(
            file_path=os.path.join(configuration.INPUT_DIR, f"{prefix}_climate_cover_data.csv"),
            permitted_vector_lengths=[1] + [i * 12 for i in range(1, N_YEARS + 1)],
            target_vector_length=12 * N_YEARS,
        )
        if "temp" in climate_cover_data:
            climate_cover_data = data_handler.resolve_evap_pet(climate_cover_data)
        vector_input_data = vector_input_data | climate_cover_data

    validation_errors = (
        data_handler.validate_all_grouped_headers(vector_input_data)
        + data_handler.validate_species_data(vector_input_data)
        + data_handler.validate_required_mgmt_keys(vector_input_data)
    )

    # Load the three species-lookup tables once here, at the shared import/validate
    # step, rather than inside calculate_emissions.py. This ensures a malformed
    # tree_params.csv/crop_params.csv/biomass_pool_params.csv is reported alongside the
    # other input errors above, instead of surfacing as a mid-calculation crash.
    tree_species_data = crop_species_data = pool_species_data = None
    try:
        tree_species_data = TreeParams.load_tree_species_data()
    except ValueError as e:
        validation_errors.append(str(e))
    try:
        crop_species_data = CropParams.load_crop_species_data()
    except ValueError as e:
        validation_errors.append(str(e))
    try:
        pool_species_data = TreeModel.load_biomass_pool_species_data()
    except ValueError as e:
        validation_errors.append(str(e))

    # Load and validate the Monte Carlo distributions file, if supplied, so a
    # malformed file is reported alongside other input errors, instead of
    # surfacing as a mid-run crash.
    distribution_dict = None
    if arguments["n-samples"] and arguments["distribution-file-name"]:
        distribution_file_path = os.path.join(configuration.INPUT_DIR, arguments["distribution-file-name"])
        try:
            distribution_dict = distribution_handler.load_distributions(distribution_file_path, vector_input_data)
        except ValueError as e:
            validation_errors.append(str(e))

    if validation_errors:
        raise ValueError("\n".join(validation_errors))

    allometric_keys = arguments["allometric-keys"]

    gwp = arguments["gwp"]

    climate_vectors = None

    if "temp" in vector_input_data:
        climate_vectors = (
                vector_input_data["temp"],
                vector_input_data["rain"],
                vector_input_data["evap"],
                vector_input_data.get("temp_std"),
                vector_input_data.get("rain_std"),
                vector_input_data.get("evap_std"),
                )
    
    use_climate_api = arguments["use-climate-api"]
    use_climate_forecast = arguments["use-climate-forecasts"]
    model_climate_uncertainty = arguments["model-climate-uncertainty"]

    # from_location() returns:
    # - a dict with one entry if the climate.csv, climate_cover.csv or historical weather API are used
    # - a dict with multiple entries if the forecast weather API is used.
    climate_dict = Climate.from_location(get_location(vector_input_data), use_climate_api=use_climate_api, climate_vectors=climate_vectors, use_climate_forecast=use_climate_forecast)
    
    if len(climate_dict) == 1: # If only one set of climate data is returned, use it.
        climate_data_type = mc_climate_data_type = next(iter(climate_dict))
        climate = mc_climate = climate_dict[climate_data_type]
        climate_sampling_mode = (
            Climate.ClimateSamplingMode.PARAMETRIC
            if climate_data_type == "user data, split file"
            else Climate.ClimateSamplingMode.FIXED
        )
    else: # multiple sets of climate data from API forecast models, use_climate_forecast must be true
        climate_models_mean = Climate.average_climate_models(climate_dict)
        climate_forecast_models = climate_dict
        climate = climate_models_mean
        if model_climate_uncertainty is not True:
            climate_data_type = mc_climate_data_type = "forecast model average"
            mc_climate = climate
            climate_sampling_mode = Climate.ClimateSamplingMode.FIXED
        else: # == monte_carlo w climate uncertainty, single run uses average
            climate_data_type = "forecast model average"
            mc_climate_data_type = "forecast models sampled"
            mc_climate = climate_forecast_models
            climate_sampling_mode = Climate.ClimateSamplingMode.FORECAST_MODEL

    deficit = climate.rain - climate.evaporation
    deficit_warning = None
    if np.all(deficit < 0):
        deficit_warning = "Warning: Evaporation always exceeds rainfall in the climate data. Please check the climate data and ensure it is correct."
    use_soil_api = arguments["use-soil-api"]
    plot_id = vector_input_data["plot_name"] if "plot_name" in vector_input_data else None
    location = get_location(vector_input_data)
    soil_params, soil_observations = SoilParams.get_soil_params(
        location=location, use_soil_api=use_soil_api, plot_id=plot_id)

    # Save stuff

    # starting plot output number
    st = 1

    out_dir = Path(configuration.OUTPUT_DIR + "_" + mod_run + "_plot_" + str(n + st))

    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)

    val_dir = Path(os.path.join(out_dir, "validated_inputs"))

    if os.path.exists(val_dir):
        shutil.rmtree(val_dir)
    os.makedirs(val_dir)

    run_dir = Path(os.path.join(out_dir, "single_run"))

    if os.path.exists(run_dir):
        shutil.rmtree(run_dir)
    os.makedirs(run_dir)

    repo_state = get_repo_state()
    write_run_metadata(
        str(run_dir / "run_metadata.txt"),
        soil_model_type,
        repo_state,
        monte_carlo=bool(arguments["n-samples"]),
        climate_data_type=climate_data_type,
        deficit_warning=deficit_warning,
    )

    plot_name = str(run_dir / f"plot_{n + st}")

    datasets = [
        ("plot", scalar_input_data),
        ("mgmt", mgmt_input_data),
        ("tree_size", tree_size_data),
    ]

    for name, d in datasets:
        cols = list(d.keys())

        arrays = [np.atleast_1d(np.asarray(d[k], dtype=float)) for k in cols]

        # All columns must be the same length
        target_len = max(a.size for a in arrays)
        padded = []
        for a in arrays:
            if a.size < target_len:
                a = np.pad(a, (0, target_len - a.size), constant_values=np.nan)
            padded.append(a)

        data_to_save = np.column_stack(padded)

        out_path = os.path.join(val_dir, f"validated_{name}_input_data_{st}.csv")
        csv_handler.print_csv(file_out=out_path, array=data_to_save, col_names=cols)

    if arguments.get("split-input-file-id") is not None:
        cols = list(climate_cover_data.keys())
        data_to_save = np.column_stack([np.asarray(climate_cover_data[k], dtype=float) for k in cols])
        csv_handler.print_csv(file_out=os.path.join(val_dir, f"validated_climate_data_{st}.csv"), array=data_to_save, col_names=cols)

    if distribution_dict is not None:
        cols = list(distribution_handler.DistributionSpec._fields)
        data_to_save = [list(spec) for spec in distribution_dict.values()]
        csv_handler.print_csv(
            file_out=os.path.join(val_dir, f"validated_distributions_input_{st}.csv"),
            array=data_to_save,
            col_names=cols,)
    
    if arguments["n-samples"]:
        n_samples = arguments["n-samples"]
        stability_samples = round((arguments["stability-samples"]/100)*n_samples)
        mc_dir = out_dir / "monte_carlo"
        mc_plot_name = str(mc_dir / f"plot_{n + st}")
        # mc_results contains a list of n-samples Monte Carlo run results, each with base/project emissions and other outputs.
        mc_results = run_monte_carlo(
            base_input_dict=vector_input_data,
            soil_params=soil_params,
            climate=mc_climate,
            n_samples=n_samples+stability_samples,
            create_forward_soil_model=ForwardSoilModel.create,
            create_inverse_soil_model=InverseSoilModel.create,
            n_proj_cohorts=N_PROJ_COHORTS,
            n_base_cohorts=N_BASE_COHORTS,
            sample_emission_factors=arguments["sample-emission-factors"],
            climate_sampling_mode=climate_sampling_mode,
            distribution_dict=distribution_dict,
            allometry=allometric_keys,
            gwp=gwp,
            seed=arguments["seed"],
            tree_species_data=tree_species_data,
            crop_species_data=crop_species_data,
            pool_species_data=pool_species_data,
        )

        mc_summary = summarise_mc_results(mc_results[:n_samples])
        write_all_mc_summary_csv(mc_summary, n + st, mc_dir, n_samples)
        if stability_samples > 0:
            stability_summary = summarise_mc_results(mc_results)
            stability_threshold = 0.01 
            # IPCC 2006 Vol 1 Ch3: "when the estimate for the [95 percent] confidence range is determined to within ± 1%, then an adequately stable result has been found". We use 90% here. 
            # IPCC designed for natoiional reporting, but is the basis for the uncertainty quantification approach we take. # TODO: _review
            # Outputs after n + stability samples are not saved as csvs. The only persistent report is in the metadata.
            stability_metrics = {key: np.abs((stability_summary.diff_total[key] - mc_summary.diff_total[key])/mc_summary.diff_total[key]) for key in mc_summary.diff_total}

            if stability_metrics["emit_q05"] > stability_threshold or stability_metrics["emit_q95"] > stability_threshold:
                stability_status = f"Distribution stability threshold ({round(stability_threshold * 100,1)} %) exceeded."
            else: 
                stability_status = f"Distribution stability threshold ({round(stability_threshold * 100,1)} %) met."
            stability_status += (f"\n    q05 changed by {round(stability_metrics['emit_q05'] * 100,1)} % \n"
                  f"    q95 changed by {round(stability_metrics['emit_q95'] * 100,1)} % \n"
                  f"    when {stability_samples} extra samples were run.")

        if soil_observations is not None:
            project_soc_list = [
                result.project_forward_soil_data
                for result in mc_results
                ]
            soc_model_validation = compare_model_measured_delta_soc(forward_soil_models = project_soc_list, obs_data = soil_observations, n_years=N_YEARS)
            save_comparison_delta_soc(soc_deltas=soc_model_validation, filepath=mc_dir, filename=f"plot_{n + st}_{n_samples}samples_soil_model_validation.csv")

        write_mc_metadata(
            output_path=str(mc_dir / "mc_run_metadata.txt"),
            project_name=project_name,
            n_samples=n_samples,
            seed=arguments["seed"],
            soil_model_type=soil_model_type,
            repo_state=repo_state,
            soil_params=soil_params,
            distribution_dict=True if arguments["distribution-file-name"] else False,
            climate=mc_climate,
            climate_data_type=mc_climate_data_type,
            climate_sampling_mode=climate_sampling_mode,
            sample_emission_factors=arguments["sample-emission-factors"],
            stability_status=stability_status if stability_samples > 0 else "Stability checks not run."
        )

        ## MC plots

        plot_tree_projects_mc(mc_summary.tree_stocks, mc_summary.tree_balance, mc_plot_name)
        
        plt.close()
               
        ForwardSoilModule.plot_MC(
            np.column_stack((mc_summary.soil_stocks["base_SOC_mean"],
                             mc_summary.soil_stocks["base_SOC_q05"],
                             mc_summary.soil_stocks["base_SOC_q95"])),
            no_of_years=N_YEARS,
            legend_string="baseline, 90% uncertainty interval",
        )
        
        ForwardSoilModule.plot_MC(
            np.column_stack((mc_summary.soil_stocks["project_SOC_mean"],
                             mc_summary.soil_stocks["project_SOC_q05"],
                             mc_summary.soil_stocks["project_SOC_q95"])),
            no_of_years=N_YEARS,
            legend_string="project, 90% uncertainty interval",
            save_name=mc_plot_name + "_soilModel_mc.png",
        )
        plt.close()
        
        Emit.plot(np.column_stack(( mc_summary.base_yearly["emit_mean"],
                                    mc_summary.base_yearly["emit_q05"],
                                    mc_summary.base_yearly["emit_q95"],)),
                                    legend_string="baseline, 90% uncertainty interval", monte_carlo=True)
        Emit.plot(np.column_stack(( mc_summary.project_yearly["emit_mean"],
                                    mc_summary.project_yearly["emit_q05"],
                                    mc_summary.project_yearly["emit_q95"],)),
                                    legend_string="project, 90% uncertainty interval", monte_carlo=True)
        
        plt.savefig(mc_plot_name + "_emissions_mc.png")
        plt.close()

        Emit.plot(np.column_stack((mc_summary.diff_yearly["emit_mean"],
                                   mc_summary.diff_yearly["emit_q05"],
                                   mc_summary.diff_yearly["emit_q95"],)),
                                   legend_string="difference, 90% uncertainty interval", monte_carlo=True)
        
        plt.savefig(mc_plot_name + "_emissions_diff_mc.png")
        plt.close()

        print(
            f"\nMonte Carlo complete: {len(mc_results)} samples total, {stability_samples} added to check stability\n"
            f"  Summaries written to: {mc_dir}\n"
            f"  Total emission difference at {n_samples} samples:\n"
            f"    mean: {mc_summary.diff_total['emit_mean']:.4f} t CO2 ha^-1\n"
            f"    std: {mc_summary.diff_total['emit_std']:.4f} t CO2 ha^-1"
        )

        if stability_samples > 0:
            print(stability_status)
        


    intervention_emissions = handle_intervention(
            intervention_input=vector_input_data,
            climate=climate,
            soil=soil_params,
            n_proj_cohorts=N_PROJ_COHORTS,
            n_base_cohorts=N_BASE_COHORTS,
            allometry=allometric_keys,
            gwp=gwp,
            create_forward_soil_model=ForwardSoilModel.create,
            create_inverse_soil_model=InverseSoilModel.create,
            tree_species_data=tree_species_data,
            crop_species_data=crop_species_data,
            pool_species_data=pool_species_data,
        )

    if soil_observations is not None:
        soc_model_validation = compare_model_measured_delta_soc(forward_soil_models = [intervention_emissions.project_forward_soil_data],obs_data = soil_observations, n_years=N_YEARS)
        save_comparison_delta_soc(soc_deltas=soc_model_validation, filepath=run_dir, filename=f"plot_{n + st}_model_validation.csv")

    # ----------
    # Printing to stdout
    # ----------
    if arguments["print-to-stdout"]:
        # Print some stuff?
        SoilParams.print_to_stdout(intervention_emissions.soil)

        print_tree_growths(intervention_emissions.tree_growths)

        print_tree_projects(intervention_emissions.tree_projects)

        ForwardSoilModule.print_to_stdout(
            intervention_emissions.for_soil, no_of_years=N_YEARS, label="initialisation"
        )
        ForwardSoilModule.print_to_stdout(
            intervention_emissions.base_forward_soil_data,
            no_of_years=N_YEARS,
            label="baseline",
        )
        ForwardSoilModule.print_to_stdout(
            intervention_emissions.project_forward_soil_data,
            no_of_years=N_YEARS,
            label="project",
        )
        # =============================================================================

        # Crop Emissions
        print_crop_emissions(
            intervention_emissions.crop_base_emissions,
            intervention_emissions.crop_project_emissions,
            intervention_emissions.crop_difference,
        )
        # =============================================================================

        # Fertilizer Emissions
        print_fertilizer_emissions(
            fertiliser_base_emissions=intervention_emissions.fertiliser_base_emissions,
            fertiliser_project_emissions=intervention_emissions.fertiliser_project_emissions,
            fertiliser_difference=intervention_emissions.fertiliser_difference,
            n_years=N_YEARS,
        )
        # =============================================================================

        # Litter Emissions
        print_litter_emissions(
            litter_base_emissions=intervention_emissions.litter_base_emissions,
            litter_project_emissions=intervention_emissions.litter_project_emissions,
            litter_difference=intervention_emissions.litter_difference,
            n_years=N_YEARS,
        )
        # =============================================================================

        # Fire Emissions
        print_fire_emissions(
            fire_base_emissions=intervention_emissions.fire_base_emissions,
            fire_project_emissions=intervention_emissions.fire_project_emissions,
            fire_difference=intervention_emissions.fire_difference,
            n_years=N_YEARS,
        )
        # =============================================================================

        # Tree Eemissions
        print_tree_emissions(
            tree_base_emissions=intervention_emissions.tree_base_emissions,
            tree_project_emissions=intervention_emissions.tree_project_emissions,
            tree_difference=intervention_emissions.tree_difference,
            n_years=N_YEARS,
        )
        # =============================================================================

        # Soil Emissions
        print_soil_emissions(
            soil_base_emissions=intervention_emissions.soil_base_emissions,
            soil_project_emissions=intervention_emissions.soil_project_emissions,
            soil_difference=intervention_emissions.soil_difference,
            n_years=N_YEARS,
        )
        # =============================================================================

    # Total Emissions
    emit_difference = (
        intervention_emissions.emit_project_emissions
        - intervention_emissions.emit_base_emissions
    )

    # print_total_emissions( # TODO: consider what needs printing at command line. Whatever it is is very temporary and should be headlines only.
    #     emit_base_emissions=intervention_emissions.emit_base_emissions,
    #     emit_project_emissions=intervention_emissions.emit_project_emissions,
    #     emit_difference=emit_difference,
    #     n_years=N_YEARS,
    # )
    # =============================================================================

    # Summary of GHG pools
    summary_difference_data = [
        ["Difference Type", "Value", "Units"],
        [
            "Total Crop Difference",
            f"{sum(intervention_emissions.crop_difference):.2f}",
            "t CO2 ha^-1",
        ],
        [
            "Total Fertiliser Difference",
            f"{sum(intervention_emissions.fertiliser_difference):.2f}",
            "t CO2 ha^-1",
        ],
        [
            "Total Litter Difference",
            f"{sum(intervention_emissions.litter_difference):.2f}",
            "t CO2 ha^-1",
        ],
        [
            "Total Fire Difference",
            f"{sum(intervention_emissions.fire_difference):.2f}",
            "t CO2 ha^-1",
        ],
        [
            "Total Tree Difference",
            f"{sum(intervention_emissions.tree_difference):.2f}",
            "t CO2 ha^-1",
        ],
        [
            "Total Soil Difference",
            f"{sum(intervention_emissions.soil_difference):.2f}",
            "t CO2 ha^-1",
        ],
        ["Total Difference", f"{sum(emit_difference):.2f}", "t CO2 ha^-1"],
    ]

    accounting_year = N_YEARS

    summary_difference_title = (
        f"SUMMARY OF EMISSIONS for Year {accounting_year} (t CO2)"
    )

    print()  # Newline
    print()  # Newline
    print(summary_difference_title)
    print("=" * len(summary_difference_title))
    print(tabulate(summary_difference_data, tablefmt="fancy_grid"))
    # =============================================================================

    # Save stuff

    Climate.save(intervention_emissions.climate, plot_name + "_climate.csv")

    SoilParams.save(intervention_emissions.soil, plot_name + "_soil.csv")

    save_tree_growths(intervention_emissions.tree_growths, plot_name)

    save_tree_projects(intervention_emissions.tree_projects, plot_name=plot_name)

    save_crop_data(
        intervention_emissions.crop_base,
        intervention_emissions.crop_project,
        plot_name,
        "crop_model",
    )
    save_crop_data(
        intervention_emissions.crop_par_base,
        intervention_emissions.crop_par_project,
        plot_name,
        "crop_params",
    )

    InverseSoilModule.save(
        intervention_emissions.inverse_soil_model, plot_name + "_invSoil.csv"
    )
    ForwardSoilModule.save(
        forward_soil_model=intervention_emissions.for_soil,
        no_of_years=N_YEARS,
        file=plot_name + "_forSoil.csv",
    )

    ForwardSoilModule.save(
        forward_soil_model=intervention_emissions.base_forward_soil_data,
        no_of_years=N_YEARS,
        file=plot_name + "_soil_model_base.csv",
    )
    ForwardSoilModule.save(
        forward_soil_model=intervention_emissions.project_forward_soil_data,
        no_of_years=N_YEARS,
        file=plot_name + "_soil_model_proj.csv",
    )

    Emit.save(
        intervention_emissions.emit_base_emissions,
        intervention_emissions.emit_project_emissions,
        plot_name + "_emit_proj.csv",
    )

    data = {
        "emit_base_emissions": intervention_emissions.emit_base_emissions,
        "emit_project_emissions": intervention_emissions.emit_project_emissions,
        "emit_difference": emit_difference,
        "soil_base_emissions": intervention_emissions.soil_base_emissions,
        "soil_project_emissions": intervention_emissions.soil_project_emissions,
        "soil_difference": intervention_emissions.soil_difference,
        "tree_base_emissions": intervention_emissions.tree_base_emissions,
        "tree_project_emissions": intervention_emissions.tree_project_emissions,
        "tree_difference": intervention_emissions.tree_difference,
        "fire_base_emissions": intervention_emissions.fire_base_emissions,
        "fire_project_emissions": intervention_emissions.fire_project_emissions,
        "fire_difference": intervention_emissions.fire_difference,
        "litter_base_emissions": intervention_emissions.litter_base_emissions,
        "litter_project_emissions": intervention_emissions.litter_project_emissions,
        "litter_difference": intervention_emissions.litter_difference,
        "fertiliser_base_emissions": intervention_emissions.fertiliser_base_emissions,
        "fertiliser_project_emissions": intervention_emissions.fertiliser_project_emissions,
        "fertiliser_difference": intervention_emissions.fertiliser_difference,
        "crop_base_emissions": intervention_emissions.crop_base_emissions,
        "crop_project_emissions": intervention_emissions.crop_project_emissions,
        "crop_difference": intervention_emissions.crop_difference,
    }

    write_emissions_csv(run_dir, n, st, data)

    # Plot stuff
    plot_tree_projects(intervention_emissions.tree_projects, plot_name)

    plt.close()

    ForwardSoilModule.plot(
        intervention_emissions.for_soil,
        no_of_years=N_YEARS,
        legend_string="initialisation",
        is_initialisation=True
    )

    ForwardSoilModule.plot(
        intervention_emissions.base_forward_soil_data,
        no_of_years=N_YEARS,
        legend_string="baseline",
    )

    ForwardSoilModule.plot(
        intervention_emissions.project_forward_soil_data,
        no_of_years=N_YEARS,
        legend_string="project",
        save_name=plot_name + "_soilModel.png",
    )
    plt.close()

    Emit.plot(intervention_emissions.emit_base_emissions, legend_string="baseline")
    Emit.plot(intervention_emissions.emit_project_emissions, legend_string="project")

    plt.savefig(plot_name + "_emissions.png")
    plt.close()

    Emit.save(
        emit_base_emissions=intervention_emissions.emit_base_emissions,
        emit_proj_emissions=intervention_emissions.emit_project_emissions,
        file=plot_name + "_emissions.csv",
    )

    return (
        sum(intervention_emissions.crop_difference),
        sum(intervention_emissions.fertiliser_difference),
        sum(intervention_emissions.litter_difference),
        sum(intervention_emissions.fire_difference),
        sum(intervention_emissions.tree_difference),
        sum(intervention_emissions.soil_difference),
        sum(emit_difference),
    )


if __name__ == "__main__":
    number_of_rows = 1
    # number_of_rows = number of plots
    # NOTE: as of v1.2, this code is not fully set up to process multiple plots during the same run.
    # This is on a list of intended updates for the future. To run multiple plots, please
    # run the command line script with individual input files for each plot.

    # Get command line arguments
    arguments = io_handler.get_arguments_interactively()

    mod_run = arguments["output-title"]

    emit_output_data = []
    for n in range(number_of_rows):
        emit_output_data.append(main(n, arguments))
