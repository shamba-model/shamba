#!/usr/bin/python

"""Module for io related functions in the SHAMBA program."""

import logging as log
import os
import sys
from datetime import datetime
import questionary
from questionary import Validator, ValidationError
from questionary import Choice

from model import configuration
import model.tree_growth as TreeGrowth
from model.soil_models.soil_model_types import SoilModelType
from model.common.constants import (
    DEFAULT_USE_CLIMATE_API,
    DEFAULT_USE_SOIL_API,
    DEFAULT_ALLOMORPHY,
    DEFAULT_GWP,
    GWP_list,
)
from model.common.validations import validate_integer, validate_numerical


def _ask(prompt_obj):
    """Exit cleanly if the user cancels a prompt (Ctrl+C returns None from questionary)."""
    result = prompt_obj.ask()
    if result is None:
        print("\nRun cancelled.")
        sys.exit(0)
    return result


def _print_run_summary(arguments):
    gwp_label = next((k for k, v in GWP_list.items() if v == arguments["gwp"]), "unknown")
    rows = [
        ("Project name", arguments["project-name"]),
        ("Source directory", arguments["source-directory"]),
        ("Input format", "Split files" if arguments.get("split-input-file-id") else "Single file"),
    ]
    if arguments.get("split-input-file-id"):
        rows.append(("Split input prefix", arguments["split-input-file-id"]))
    else:
        rows.append(("Input file", arguments.get("input-file-name", "")))
    rows += [
        ("Use climate API", arguments["use-climate-api"]),
        ("Use climate forecasts", arguments.get("use-climate-forecasts") if arguments["use-climate-forecasts"] is not None else "NA - climate API not used"),
        ("Use soil API", arguments["use-soil-api"]),
        ("Tree cohorts", arguments["n-proj-cohorts"]),
        ("Allometric keys", ", ".join(str(k) for k in arguments["allometric-keys"])),
        ("GWP", gwp_label),
        ("Print to stdout", arguments["print-to-stdout"]),
        ("Output title", arguments["output-title"]),
    ]
    if arguments.get("n-samples"):
        rows += [
            ("Monte Carlo samples", arguments["n-samples"]),
            ("Stability proportion", arguments["stability-samples"]),
            ("Distribution file", arguments.get("distribution-file-name") or "(none)"),
            ("Sample emission factors", arguments["sample-emission-factors"]),
            ("Model climate forecast uncertainty", arguments.get("model-climate-uncertainty") if arguments["model-climate-uncertainty"] is not None else "NA - climate forecasts not used"),
            ("Seed", arguments["seed"] if arguments["seed"] is not None else "(random)"),
        ]
    else:
        rows.append(("Monte Carlo", "No"))

    print("\n--- Run settings ---")
    key_width = max(len(k) for k, _ in rows)
    for key, val in rows:
        print(f"  {key:<{key_width}}  {val}")
    print()


def get_arguments_interactively():
    """
    Prompt the user for arguments interactively using the `questionary` library.
    Return a dictionary containing the argument values.
    """
    arguments = {}

    # Display instructions using a pure print — not necessary to prompt here
    print(
        """
INSTRUCTIONS

___________________________STEP 1: create main input file(s) _____________________
--------------------------- Option 1: Single input file---------------------------
Complete in full the Excel worksheet 'SHAMBA input output template v1.2',
(located in the 'data-input-templates' folder) including all references 
for information. The reviewer will reject the modelling unless it is fully
referenced. See the instructions in the Excel worksheet.

On the '_questionnaire' worksheet, you must enter a value in each of the
blue cells in the 'Input data' column (column K) in response to each 
'data collection question', otherwise the model will not run properly. 
If the question is not relevant to the land use you are modelling, enter zero.
If you want to use biomass data (kg C per tree) instead of diameter at breast 
height (cm) for your tree cohorts, you must manually add the biomass columns. 
See instructions in STEP 5, below.

To run the model for a particular intervention, save the `input` sheet from the 
template as a .csv file into a new `shamba/projects/"project-name"/input`
folder. This is the 'source directory'
you must specify when prompted at the command line.

-------------- Option 2: prepare split input files (vector format) ----------------
Instead of a single, one row input csv (Option 1), you can provide data split 
across four csv files.

This allows parameters to vary year-by-year and therefore results in
more accurate modelling of carbon changes and greenhouse gas emissions.
For example: the single-row input file allows a single crop yield value, applied 
over one growth phase (between start year and end year). Split input files allow 
you to enter different crop yields each year - which could represent changing 
seeding rates, a crop rotation or the impact of changing climate.

All four split input files must share a common prefix (e.g. "WL"), be saved in the 
source directory, and be named:
  {prefix}_plot_data.csv
    Scalar site parameters (one data row). Contains all fields from the main
    input file that do not vary over time (e.g. lat, lon, yrs_proj, species codes).

  {prefix}_mgmt_data.csv
    Management parameters. Each column is a parameter; each row is a year.
    Rows 0 to yrs_proj-1 cover the project period; an optional extra row at
    index yrs_proj is needed if thinning/mortality arrays are supplied, as
    those arrays are indexed 0..yrs_proj (inclusive).
    Columns with a single value will be broadcast to all years automatically.
    An initial 'year' column (0, 1, 2, ...) is recommended but not required.

    Required thinning/mortality columns (supply zeros if not applicable):
      thin_base_cohort1, thin_base_br_cohort1, thin_base_st_cohort1
      mort_base_cohort1, mort_base_br_cohort1, mort_base_st_cohort1
      thin_proj_cohort1, thin_proj_br_cohort1, thin_proj_st_cohort1
      mort_proj_cohort1, mort_proj_br_cohort1, mort_proj_st_cohort1
    For scenarios with multiple project cohorts (N = 2, 3), also supply:
      thin_proj_cohortN, thin_proj_br_cohortN, thin_proj_st_cohortN
      mort_proj_cohortN, mort_proj_br_cohortN, mort_proj_st_cohortN

    Optional thinning/mortality fraction columns for leaf, coarse root and fine root
    (per cohort, base or proj as above):
      thin_(base|proj)_leaf_cohortN, thin_(base|proj)_croot_cohortN, thin_(base|proj)_froot_cohortN
      mort_(base|proj)_leaf_cohortN, mort_(base|proj)_croot_cohortN, mort_(base|proj)_froot_cohortN
    If omitted, the species default from biomass_pool_params.csv is used instead.

    Note: the single-row input format applies the same thinning and mortality
    schedule to all project cohorts. Use the split-file format to specify
    different thinning schedules per cohort.

  {prefix}_tree_size_data.csv
    Tree size (age and diameter) measurements for each species. Must have at
    least 5 rows and at most yrs_proj rows. Each species contributes a pair of
    columns (e.g. age_sp1, diam_sp1).

  {prefix}_climate_cover_data.csv
    Monthly climate data and land cover fractions. proj_cover and base_cover
    are required; base_cover may be a single value (broadcast to all months).
    When NOT using the API, also include monthly temp, rain, and evap/pet columns
    (12 * yrs_proj rows, or a single row to broadcast). When using the API,
    only proj_cover and base_cover are needed.

See the example split files in /projects/examples/UG_TS_2016/input

_____________________STEP 2: create other required input files __________________
Other required input files are parameters for:
- biomass pools, in a file called `biomass_pool_params.csv` (must contain one
  5-row pool block - leaf, branch, stem, croot, froot - per species, in the
  same species order as `tree_params.csv`),
- crops, in a file called `crop_params.csv`,
- litter in a file called `litter_params.csv`,
- trees in a file called `tree_params.csv`
These should be saved in the source directory (alongside the file from STEP 1).

Default parameter files are available in `shamba/default_input`. 
hese should either:
1. be copied directly to your source directory and the files renamed to remove
    "_defaults" (e.g. `crop_params_defaults.csv` becomes `crop_params.csv`); OR
2. be used as templates to add your own data. The code expects files in the 
    formats shown. Refer to the SHAMBA methodology for definitions of the data
    points required.

Make sure the '_input.csv' file correctly attributes each tree cohort to the
relevant parameters in tree_params.csv under 'trees in baseline' and 
'trees in project'.

______________STEP 3 (optional): create project allometric functions ______________
If allometric functions not included in the SHAMBA code base are to be used, 
write these in a python file named 'project_allometry.py' in your source directory.
Note that this step requires greater python literacy than other steps.

Ensure:
1. each function returns aboveground biomass in kg C for a single tree measurement;
    using `tree_params.carbon` where necessary; AND
2. the file includes a dictionary called 'allometric' matching each allometric 
    function to a key, so that you can select it at the command line.

The allometric functions chosen at the command line will be used in the 
`get_biomass()` function in `tree_growth.py`. The functions are given a diameter at
breast height (dbh) measurement and the appropriate tree parameters for the cohort 
(provided by the user in STEP 2, above).

Functions using input data other than diameter at breast height 
(dbh) will need careful handling. A suggestion of how to handle this is included
in the example project (/projects/examples/UG_TS_2016/input/project_allometry.py)

Please note that any steps taken to use different allometry will need to be 
reproducible by a reviewer.

__________________STEP 4 (optional): create site soil & climate data _______________
Soil and climate data is either sourced from APIs, or from local csv files of your
own data. To use your own values for soil and climate data, csv files should
be added to the source directory (alongisde your input file).

The climate data csv must be called climate.csv and match the format shown in
/projects/examples/UG_TS_2016/input/climate.csv.
The soil data csv must be called soil-info.csv and match the format shown in
/projects/examples/UG_TS_2016/input/soil-info.csv.

________STEP 5 (optional): use biomass data instead of dbh for tree cohorts _________
If you want to use biomass data (kg C per tree) instead of diameter at breast height
(cm) for any tree cohorts, you must manually add the biomass columns to your input 
file.
Use the same naming convention as the dbh columns, but replace 'diam' with 'biomass'
(e.g. 'diam1' -> 'biomass1').
Note:
- All six biomass columns for a species must be present for the direct-input path to
 be used. If any are missing, the model falls back to diameter + allometry as normal.
- The six biomass values must correspond to the same six ages given in the age 
 columns.
_____________________________________________________________________________________
        """
    )

    # Generate timestamp for default project name
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Prompt for project name
    project_name = _ask(questionary.text(
        "Enter project name (or use auto-generated name)",
        default=f"project_{timestamp}",
    ))
    arguments["project-name"] = project_name

    # Prompt for source directory
    source_directory = _ask(questionary.text(
        "Enter source directory path relative to /projects/" " (or use example)",
        default=f"examples/UG_TS_2016/input",
    ))
    arguments["source-directory"] = source_directory

    split_input_data_presence = _ask(questionary.confirm(
        "Do you have split vector data saved in the source directory?", default=False
    ))

    # Prompt for use-{climate|soil}-api (boolean)
    use_climate_api = _ask(questionary.confirm("Use API for climate data?", default=DEFAULT_USE_CLIMATE_API))
    arguments["use-climate-api"] = use_climate_api
    use_climate_forecasts = False
    if use_climate_api:
        use_climate_forecasts = _ask(questionary.confirm("Use modelled climate forecast data instead of historical observations?", 
                                                         default=DEFAULT_USE_CLIMATE_API))
        arguments["use-climate-forecasts"] = use_climate_forecasts
    else:
        arguments["use-climate-forecasts"] = None
    
    use_soil_api = _ask(questionary.confirm("Use API for soil data?", default=DEFAULT_USE_SOIL_API))
    arguments["use-soil-api"] = use_soil_api

    # Prompt for n_{}_cohorts
    n_base_cohorts = _ask(questionary.text("Enter number of baseline tree cohorts (defaults to 0): ", validate=validate_integer, default="0"))
    arguments["n-base-cohorts"] = int(n_base_cohorts)
    # Default to 1 if integer not provided
    n_proj_cohorts = _ask(questionary.text("Enter number of project tree cohorts (defaults to 1): ", validate=validate_integer, default="1"))
    arguments["n-proj-cohorts"] = int(n_proj_cohorts)

    # Prompt for allometric key list
    own_allometry = _ask(questionary.confirm(
        "Do you have allometric functions to use that are not in SHAMBA's default list? (if yes, please see instructions):", default=False))
    own_allometric_keys = []
    allometric_keys = list(TreeGrowth.allometric.keys())
    if own_allometry == True:
        import importlib
        
        source_dir = os.path.join(configuration.PROJECT_DIR, arguments["source-directory"])
        sys.path.insert(0, source_dir)
        project_allometry = importlib.import_module('project_allometry')
        own_allometric_keys = list(project_allometry.allometric.keys())
        
    all_allometric_keys = allometric_keys + own_allometric_keys


    # Prompt for allometric key, cohort by cohort
    cohort_allometric_keys = []

    for i in range(int(n_base_cohorts)):
        selected_allometric_key = _ask(questionary.select(
            "Select an Allometric Key for baseline cohort {i}:".format(i=i+1),
            choices=all_allometric_keys, default=DEFAULT_ALLOMORPHY,
        ))
        cohort_allometric_keys.append(selected_allometric_key)

    for i in range(int(n_proj_cohorts)):
        selected_allometric_key = _ask(questionary.select(
            "Select an Allometric Key for project cohort {i}:".format(i=i+1),
            choices=all_allometric_keys, default=DEFAULT_ALLOMORPHY,
        ))
        cohort_allometric_keys.append(selected_allometric_key)
    arguments["allometric-keys"] = cohort_allometric_keys

    # Prompt for GWP
    gwp_keys = list(GWP_list.keys())
    selected_gwp_key = _ask(questionary.select(
        "Select Global Warming Potential values:", choices=gwp_keys, default=DEFAULT_GWP
    ))
    arguments["gwp"] = GWP_list[selected_gwp_key]

    # Prompt for soil model
    soil_models = [
        Choice(title="Roth C", value=SoilModelType.ROTH_C),
        Choice(title="Example Soil Model", value=SoilModelType.EXAMPLE),
    ]

    # selected_soil_model = questionary.select( # TODO fixme if multiple soil models added
    #     "Select a soil model:",
    #     choices=soil_models,
    #     default=SoilModelType.ROTH_C
    # ).ask()
    arguments["soil-model"] = SoilModelType.ROTH_C

    # Prompt for whether to print to stdout
    print_to_stdout = _ask(questionary.confirm("Results will be saved to csv files. Do you also want to print all to stdout?", default=False))
    arguments["print-to-stdout"] = print_to_stdout

    # Prompt for input file name with default
    if split_input_data_presence:
        split_input_file_id = _ask(questionary.text(
            "Enter the prefix of the split input data files:", default="WL"
        ))
        arguments["split-input-file-id"] = split_input_file_id
    else:
        input_file_name = _ask(questionary.text(
            "Enter the name of the single input file:", default="WL_input.csv"
        ))
        arguments["input-file-name"] = input_file_name

    monte_carlo = _ask(questionary.confirm("Do you want to run a Monte Carlo analysis?", default=False))
    arguments["model-climate-uncertainty"] = None
    if monte_carlo:
        n_samples = _ask(questionary.text("Enter the number of Monte Carlo samples to run:", validate=validate_integer, default="1000")) 
        arguments["n-samples"] = int(n_samples)
        stability_percent = _ask(questionary.text("To run a stability check, enter a non-zero % of additional samples to run (default 10%):", validate = validate_numerical, default = "10"))
        arguments["stability-samples"] = int(stability_percent)
        distribution_filename = _ask(questionary.text(
            "If you want to use user-specified distributions, enter the name of your file:",
            default="",
        ))
        arguments["distribution-file-name"] = distribution_filename if distribution_filename.strip() else None
        arguments["sample-emission-factors"] = _ask(questionary.confirm("Do you want to include uncertainty of emission factors?", default=False))
        if use_climate_forecasts:
            arguments["model-climate-uncertainty"] = _ask(questionary.confirm("Do you want to model climate change forecast uncertainty?", default=False))
        else:
            arguments["model-climate-uncertainty"] = None
        seed_str = _ask(questionary.text(
            "Enter a random seed for reproducibility (leave blank for a random run):",
            default="",
        ))
        arguments["seed"] = int(seed_str) if seed_str.strip() else None
    else:
        arguments["n-samples"] = None
        arguments["distribution-file-name"] = None
        arguments["sample-emission-factors"] = False
        arguments["seed"] = None

    # Prompt for output title
    output_title = _ask(questionary.text(
        "Enter the title of the output file:", default="WL"
    ))
    arguments["output-title"] = output_title

    # Show summary and ask for confirmation before starting the model run
    _print_run_summary(arguments)
    confirmed = _ask(questionary.confirm("Proceed with these settings?", default=True))
    if not confirmed:
        print("Run cancelled.")
        sys.exit(0)

    # Set logging configuration
    log.basicConfig(format="%(levelname)s: %(message)s", level=log.INFO)

    return arguments
