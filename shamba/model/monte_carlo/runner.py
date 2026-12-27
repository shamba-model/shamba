from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, NamedTuple, Any, Callable, Optional, Tuple
import csv
import concurrent.futures
import model.soil_params as SoilParams
from model.common.calculate_emissions import InterventionReturnData, handle_intervention
import model.common.constants as CONSTANTS
import model.monte_carlo.sampler as sampler
import numpy as np
from model.emit import EmissionFactors
from model.monte_carlo.model_parameter_distributions import MODEL_PARAMETER_DISTRIBUTIONS
from model.monte_carlo.distribution_handler import DistributionSpec
from model.climate import ClimateData, ClimateSamplingMode
from model.tree_params import TREE_SPECIES_PARAM_FIELDS, TREE_SPECIES_DIST_KEY_PATTERN
from model.crop_params import CROP_SPECIES_PARAM_FIELDS, CROP_SPECIES_DIST_KEY_PATTERN
from model.tree_model import _BIOMASS_POOLS, BIOMASS_POOL_PARAM_FIELDS, BIOMASS_POOL_DIST_KEY_PATTERN
from model.soil_models.soil_model_params import RothCParams, SoilModelParams, ROTH_C_DIST_KEYS
from model.soil_models.soil_model_types import SoilModelType

class MCSummaries(NamedTuple):
    base_yearly: Dict[str, np.ndarray]
    project_yearly: Dict[str, np.ndarray]
    diff_yearly: Dict[str, np.ndarray]
    diff_total: Dict[str, np.ndarray]
    soil_stocks: Dict[str, np.ndarray]
    tree_stocks: Dict[str, Dict[str, np.ndarray]]
    tree_balance: Dict[str, Dict[str, np.ndarray]]

class SampleArgs(NamedTuple):
    perturbed_intervention_input: Dict[str, Any]
    create_forward_soil_model: Callable
    create_inverse_soil_model: Callable
    n_proj_cohorts: int
    n_base_cohorts: int
    soil_params: SoilParams.SoilParamsData
    climate: ClimateData
    tree_species_data: Dict[int, Dict]
    crop_species_data: Dict[int, Dict]
    pool_species_data: Dict[int, Dict]
    soil_model_params: Optional[SoilModelParams] = None
    emission_factors: EmissionFactors = EmissionFactors()
    allometry: List[str] = CONSTANTS.DEFAULT_ALLOMORPHY
    gwp: dict = CONSTANTS.GWP_list[CONSTANTS.DEFAULT_GWP]



def _partition_distributions(
    dist: Optional[Dict[str, DistributionSpec]],
) -> Tuple[
    Dict[str, DistributionSpec],
    Dict[str, DistributionSpec],
    Dict[str, DistributionSpec],
    Dict[str, DistributionSpec],
    Dict[str, DistributionSpec],
    Dict[str, DistributionSpec],
]:
    """Split a user distributions dict by key pattern to suit 
    routing in the Monte Carlor runner (run_monte_carlo).

    RothC entries (roth_c_{field}, matching RothCParams._fields) route to
    sample_soil_model_params(). 
    
    Species-lookup entries (tree_*_sp{N}, crop_*_sp{N}, pool_*_sp{N}) route
    to sample_species_params() for their own species-lookup table.
    
    Emission factor entries (ef_burn_*, combustion_factor_*, volatile_frac_*)
    route to sample_model_params() if the user opts to sample emission factors.
    If there are no distributions specified for emission factors, the default 
    values are used.
    
    Everything else falls through to draw_samples() against the flat
    intervention-input dict, which does a direct dict lookup per key and would
    raise a KeyError on a roth_c or species key, which have a different dict
    shape.

    Whilst upstream parts of the code are generic in handling SoilModelParams, 
    the Monte Carlo runner currently does not include soil_model_type checks and
    is currently hard-coded to RothCParams, so this function only handles RothC keys.
    """
    roth_c, tree_species, crop_species, pool_species, emission_factors, input_dict = {}, {}, {}, {}, {}, {}
    for key, spec in (dist or {}).items():
        if key in ROTH_C_DIST_KEYS:
            roth_c[key] = spec
        elif key in MODEL_PARAMETER_DISTRIBUTIONS:
            emission_factors[key] = spec
        elif TREE_SPECIES_DIST_KEY_PATTERN.match(key):
            tree_species[key] = spec
        elif CROP_SPECIES_DIST_KEY_PATTERN.match(key):
            crop_species[key] = spec
        elif BIOMASS_POOL_DIST_KEY_PATTERN.match(key):
            pool_species[key] = spec
        else:
            input_dict[key] = spec
    return roth_c, tree_species, crop_species, pool_species, emission_factors, input_dict


def _run_single_sample(arguments: SampleArgs):
    return handle_intervention(
        intervention_input=arguments.perturbed_intervention_input,
        climate = arguments.climate,
        soil = arguments.soil_params,
        create_forward_soil_model=arguments.create_forward_soil_model,
        create_inverse_soil_model=arguments.create_inverse_soil_model,
        n_proj_cohorts=arguments.n_proj_cohorts,
        n_base_cohorts=arguments.n_base_cohorts,
        allometry=arguments.allometry,
        gwp=arguments.gwp,
        emission_factors=arguments.emission_factors,
        tree_species_data=arguments.tree_species_data,
        crop_species_data=arguments.crop_species_data,
        pool_species_data=arguments.pool_species_data,
        soil_model_params=arguments.soil_model_params,
    )


def run_monte_carlo(
    base_input_dict: Dict[str, Any],
    soil_params: SoilParams.SoilParamsData,
    climate,
    n_samples: int,
    create_forward_soil_model: Callable,
    create_inverse_soil_model: Callable,
    n_proj_cohorts: int,
    n_base_cohorts: int,
    tree_species_data: Dict[int, Dict],
    crop_species_data: Dict[int, Dict],
    pool_species_data: Dict[int, Dict],
    sample_emission_factors: bool = False,
    climate_sampling_mode: ClimateSamplingMode = ClimateSamplingMode.FIXED,
    distribution_dict: Optional[Dict] = None,
    model_params: Optional[EmissionFactors] = EmissionFactors(),
    emission_distribution_dict: Dict[str, DistributionSpec] = MODEL_PARAMETER_DISTRIBUTIONS,
    allometry: List[str] = CONSTANTS.DEFAULT_ALLOMORPHY,
    gwp: dict = CONSTANTS.GWP_list[CONSTANTS.DEFAULT_GWP],
    seed: Optional[int] = None,
    checkpoint_every: int = 0,
    on_checkpoint: Optional[Callable[[int, MCSummaries], None]] = None,
) -> List[InterventionReturnData]:

    rng = np.random.default_rng(seed)

    roth_c_dists, tree_species_dists, crop_species_dists, pool_species_dists, emission_factors_dists, input_dict_dists = (
        _partition_distributions(distribution_dict)
    )

    if not roth_c_dists:
        soil_model_samples = [None] * n_samples
    else:
        soil_model_samples = sampler.sample_soil_model_params(
            base=RothCParams(),
            distributions=roth_c_dists,
            key_prefix="roth_c",
            n_samples=n_samples,
            rng=rng,
        )

    soil_samples = sampler.sample_soil_params(
        soil=soil_params,
        n_samples=n_samples,
        rng=rng,
    )
    if climate_sampling_mode == ClimateSamplingMode.FIXED:
        climate_samples = [climate] * n_samples
    elif climate_sampling_mode == ClimateSamplingMode.PARAMETRIC:
        climate_samples = sampler.sample_climate_params(
            climate=climate,
            n_samples=n_samples,
            rng=rng,
        )
    elif climate_sampling_mode == ClimateSamplingMode.FORECAST_MODEL:
        climate_samples = sampler.sample_climate_forecast(
            climate=climate,
            n_samples=n_samples,
            rng=rng
        )
    else:
        raise ValueError(f"Unsupported climate sampling mode: {climate_sampling_mode}")

    tree_species_samples = sampler.sample_species_params(
        base_params=tree_species_data,
        distributions=tree_species_dists,
        param_fields=TREE_SPECIES_PARAM_FIELDS,
        key_prefix="tree",
        n_samples=n_samples,
        rng=rng,
    )
    crop_species_samples = sampler.sample_species_params(
        base_params=crop_species_data,
        distributions=crop_species_dists,
        param_fields=CROP_SPECIES_PARAM_FIELDS,
        key_prefix="crop",
        n_samples=n_samples,
        rng=rng,
    )
    pool_species_samples = sampler.sample_species_params(
        base_params=pool_species_data,
        distributions=pool_species_dists,
        param_fields=BIOMASS_POOL_PARAM_FIELDS,
        key_prefix="pool",
        n_samples=n_samples,
        rng=rng,
    )

    if sample_emission_factors:
        if emission_factors_dists is not None:
            # If the user provided emission factor distributions in their csv,
            # override the default emission factor distributions with the user-provided ones.
            # Otherwise, the default emission factor distributions will be used.
            emission_distribution_dict = emission_factors_dists
        emission_factor_samples = sampler.sample_model_params(
            n_samples=n_samples,
            rng=rng,
            base_model_params=model_params,
            distribution_dict=emission_distribution_dict
        )
    else:
        emission_factor_samples = [EmissionFactors() for _ in range(n_samples)]


    if not input_dict_dists:
        samples = [dict(base_input_dict) for _ in range(n_samples)]
    else:
        samples = sampler.draw_samples(
            base_input_dict=base_input_dict,
            distributions=input_dict_dists,
            n_samples=n_samples,
            rng=rng,
        )

    if checkpoint_every > 0:
        batch_starts = range(0, n_samples, checkpoint_every)
        batch_size = checkpoint_every
    else:
        batch_starts = [0]
        batch_size = n_samples

    results = []
    with concurrent.futures.ProcessPoolExecutor() as executor:
        for start in batch_starts:
            stop = min(start + batch_size,n_samples)
            samples_batch = samples[start:stop]
            emission_factor_samples_batch = emission_factor_samples[start:stop]
            soil_samples_batch = soil_samples[start:stop]
            climate_samples_batch = climate_samples[start:stop]
            soil_model_samples_batch = soil_model_samples[start:stop]
            tree_species_samples_batch = tree_species_samples[start:stop]
            crop_species_samples_batch = crop_species_samples[start:stop]
            pool_species_samples_batch = pool_species_samples[start:stop]
            results.extend(list(executor.map(_run_single_sample, [
                SampleArgs(
                    perturbed_intervention_input=samples_batch[i],
                    emission_factors=emission_factor_samples_batch[i],
                    create_forward_soil_model=create_forward_soil_model,
                    create_inverse_soil_model=create_inverse_soil_model,
                    n_proj_cohorts=n_proj_cohorts,
                    n_base_cohorts=n_base_cohorts,
                    soil_params=soil_samples_batch[i],
                    climate=climate_samples_batch[i],
                    soil_model_params=soil_model_samples_batch[i],
                    allometry=allometry,
                    gwp=gwp,
                    tree_species_data=tree_species_samples_batch[i],
                    crop_species_data=crop_species_samples_batch[i],
                    pool_species_data=pool_species_samples_batch[i],
                )
                for i in range(len(samples_batch))
            ])))
            if on_checkpoint:
                on_checkpoint(len(results), summarise_mc_results(results))

    return results


_QUANTILES: Tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)

_BASE_GETTERS = {
    "soil":       lambda r: r.soil_base_emissions,
    "tree":       lambda r: r.tree_base_emissions,
    "fire":       lambda r: r.fire_base_emissions,
    "litter":     lambda r: r.litter_base_emissions,
    "fertiliser": lambda r: r.fertiliser_base_emissions,
    "crop":       lambda r: r.crop_base_emissions,
    "emit":       lambda r: r.emit_base_emissions,
}

_PROJ_GETTERS = {
    "soil":       lambda r: r.soil_project_emissions,
    "tree":       lambda r: r.tree_project_emissions,
    "fire":       lambda r: r.fire_project_emissions,
    "litter":     lambda r: r.litter_project_emissions,
    "fertiliser": lambda r: r.fertiliser_project_emissions,
    "crop":       lambda r: r.crop_project_emissions,
    "emit":       lambda r: r.emit_project_emissions,
}

_DIFF_GETTERS = {
    "soil":       lambda r: r.soil_difference,
    "tree":       lambda r: r.tree_difference,
    "fire":       lambda r: r.fire_difference,
    "litter":     lambda r: r.litter_difference,
    "fertiliser": lambda r: r.fertiliser_difference,
    "crop":       lambda r: r.crop_difference,
    "emit":       lambda r: r.emit_project_emissions - r.emit_base_emissions,
}

_DIFF_TOTAL_GETTERS = {
    "emit":       lambda r: np.array(np.sum(r.emit_project_emissions) - np.sum(r.emit_base_emissions)),
}

_SOIL_MODEL_GETTERS = {
    "initialisation": lambda r: r.for_soil, # this is initialisation
    "base": lambda r: r.base_forward_soil_data,
    "project": lambda r: r.project_forward_soil_data,
}

_TREE_MODEL_GETTERS = {
    "tree_projects": lambda r: r.tree_projects
}

def _compute_summary(
    mc_results: List[Any],
    getters: Dict[str, Any],
    quantiles: Tuple[float, ...],
) -> Dict[str, np.ndarray]:
    summary = {}
    for pool_name, getter in getters.items():
        data = np.array([getter(r) for r in mc_results])  # gathers n_samples arrays of results length n_years, array: (n_samples, n_years)
        summary[f"{pool_name}_mean"] = data.mean(axis=0) # array: (n_years,)
        summary[f"{pool_name}_std"] = data.std(axis=0)
        for q in quantiles:
            label = f"q{int(round(q * 100)):02d}"
            summary[f"{pool_name}_{label}"] = np.quantile(data, q, axis=0)
    return summary

def _compute_soil_stock_summary(
    mc_results: List[Any],
    getters: Dict[str, Any], # SoilModelData getters
    quantiles: Tuple[float, ...],
) -> Dict[str, np.ndarray]:
    summary = {}
    initialisation_stocks = None
    initialisation_has_padding = False
    # If initialisation is in getters, check if all runs have the same number of years as the initialisation run. If not, we will need to handle this case separately.
    if "initialisation" in getters:
        # NB Even equal-length runs can have different fractional Cy0Year values, so their rows do not represent identical times
        raw_initialisation_stocks = [
            np.asarray(getters["initialisation"](r).SOC, dtype=float)
            for r in mc_results
        ]
        init_lengths = [len(stocks) for stocks in raw_initialisation_stocks]
        max_init_length = max(init_lengths)
        initialisation_has_padding = len(set(init_lengths)) > 1
        if initialisation_has_padding is True:
            print(f"Soil model initialisation length varies among samples. Durations {set(init_lengths)} years")
        # Pad the start of shorter initialisation results to match the longest.
        initialisation_stocks = [
            np.pad(
                stocks,
                ((max_init_length - len(stocks), 0), (0, 0)),
                constant_values=np.nan,
            )
            for stocks in raw_initialisation_stocks
        ]

    for run, getter in getters.items():
        stock_arrays = (
            initialisation_stocks
            if run == "initialisation"
            else [np.asarray(getter(r).SOC) for r in mc_results]
        )
        stocks = np.stack(stock_arrays) # stocks has shape (n_samples, n_years, n_pools) where n_pools = 4 (DPM, RPM, BIO, HUM)

        DPM = stocks[:, :, 0] # gathers n_samples arrays of results length n_years, array: (n_samples, n_years)
        RPM = stocks[:, :, 1]
        BIO = stocks[:, :, 2]
        HUM = stocks[:, :, 3]
        iom_values = np.asarray([getter(r).soil.iom for r in mc_results])[:, None]
        IOM = np.broadcast_to(iom_values, DPM.shape) # gathers n_samples arrays of results length n_years, array: (n_samples, n_years)
        SOC = stocks.sum(axis=2) + IOM
        # gathers n_samples arrays of results length n_years, array: (n_samples, n_years, n_pools)
        for pool_name, data in zip(["DPM", "RPM", "BIO", "HUM", "IOM","SOC"], [DPM, RPM, BIO, HUM, IOM, SOC]):
            mean = np.nanmean(data, axis=0) if initialisation_has_padding and run == "initialisation" else data.mean(axis=0)
            std = np.nanstd(data, axis=0) if initialisation_has_padding and run == "initialisation" else data.std(axis=0)
            summary[f"{run}_{pool_name}_mean"] = mean # array: (n_years,)
            summary[f"{run}_{pool_name}_std"] = std
            for q in quantiles:
                label = f"q{int(round(q * 100)):02d}"
                summary[f"{run}_{pool_name}_{label}"] = (
                    np.nanquantile(data, q, axis=0)
                    if initialisation_has_padding and run == "initialisation"
                    else np.quantile(data, q, axis=0)
                )
    return summary

def _compute_tree_biomass_summary(
        mc_results: List[Any], 
        getters: Dict[str, Any], 
        quantiles: Tuple[float, ...]
        ) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, Dict[str, np.ndarray]]]:
    # Extract statistics per tree project, with summaries for each biomass pool (leaf, branch, stem, croot, froot) across all runs.
    stock_summary = {}
    balance_summary = {}
    # extract number of tree projects (dependent on intervention, same for all runs)
    n_projects = max(len(getters["tree_projects"](r)) for r in mc_results)
    for project_index in range(n_projects):
        project_models = [
            getters["tree_projects"](r)[project_index] for r in mc_results
        ]
        project_stand_biomass_data = tuple(
            np.asarray(project.stand_biomass) for project in project_models
        )
        project_balance_data = {
            output_label: np.stack([
                project.balance[source_key] for project in project_models
            ])
            for source_key, output_label in (
                ("in_", "in"),
                ("out", "out"),
                ("acc", "accumulated"),
                ("bal", "balance"),
            )
        }
        project_stock_summary = {}
        project_balance_summary = {}
        for pool_index, pool_name in enumerate(_BIOMASS_POOLS):
            biomass_data = np.stack([
                stand_biomass[..., pool_index]
                for stand_biomass in project_stand_biomass_data
            ])
            project_stock_summary[f"{pool_name}_mean"] = np.nanmean(biomass_data, axis=0)
            project_stock_summary[f"{pool_name}_std"] = np.nanstd(biomass_data, axis=0)
            for q in quantiles:
                label = f"q{int(round(q * 100)):02d}"
                project_stock_summary[f"{pool_name}_{label}"] = np.nanquantile(biomass_data, q, axis=0)
        stock_summary[f"tree_project_{project_index+1}_biomass_summary"] = project_stock_summary
        for balance_label, balance_data in project_balance_data.items():
            project_balance_summary[f"{balance_label}_mean"] = np.nanmean(balance_data, axis=0)
            project_balance_summary[f"{balance_label}_std"] = np.nanstd(balance_data, axis=0)
            for q in quantiles:
                label = f"q{int(round(q * 100)):02d}"
                project_balance_summary[f"{balance_label}_{label}"] = np.nanquantile(balance_data,q ,axis=0)
        balance_summary[f"tree_project_{project_index+1}_balance_summary"] = project_balance_summary
    return stock_summary, balance_summary

def summarise_mc_results(
    mc_results: List[Any],
    quantiles: Tuple[float, ...] = _QUANTILES,
) -> MCSummaries:
    """Reduce a list of InterventionReturnData to three per-year summary dicts.

    Each dict has the same shape: columns {pool}_mean, {pool}_std,
    {pool}_q05, {pool}_q25, {pool}_q50, {pool}_q75, {pool}_q95 for pools
    soil, tree, fire, litter, fertiliser, crop, emit. Values represent
    baseline emissions, project emissions, and their difference respectively.
    """
    tree_stocks, tree_balance = _compute_tree_biomass_summary(
        mc_results, _TREE_MODEL_GETTERS, quantiles
    )
    return MCSummaries(
        base_yearly=_compute_summary(mc_results, _BASE_GETTERS, quantiles),
        project_yearly=_compute_summary(mc_results, _PROJ_GETTERS, quantiles),
        diff_yearly=_compute_summary(mc_results, _DIFF_GETTERS, quantiles),
        diff_total=_compute_summary(mc_results, _DIFF_TOTAL_GETTERS, quantiles),
        soil_stocks=_compute_soil_stock_summary(mc_results, _SOIL_MODEL_GETTERS, quantiles),
        tree_stocks=tree_stocks,
        tree_balance=tree_balance,
    )


def _csv_float(value, significant_figures=5):
    """Format a numeric value for CSV output with limited significant figures."""
    value = float(value)
    return "0" if value == 0 else f"{value:.{significant_figures}g}"


def write_mc_summary_csv(summary: Dict[str, np.ndarray], output_path: str) -> None:
    """Write a summary dict to a CSV file, one row per year."""
    cols = list(summary.keys())
    if type(next(iter(summary.values()))) is np.float64:
        n_years = 1
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(cols)
            writer.writerow([_csv_float(summary[col]) for col in cols])
    else: 
        n_years = len(next(iter(summary.values())))
        with open(output_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["year"] + cols)
            for year in range(1, n_years + 1):
                writer.writerow(
                    [year] + [_csv_float(summary[col][year - 1]) for col in cols]
                )


def write_all_mc_summary_csv(mc_summary, code, dir, n_samples):
    output_dir = Path(dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for scenario, label in [
        (mc_summary.base_yearly,    "baseline"),
        (mc_summary.project_yearly, "project"),
        (mc_summary.diff_yearly,    "diff"),
        (mc_summary.diff_total,     "diff_total"),]:
        write_mc_summary_csv(scenario, str(output_dir / f"plot_{code}_{n_samples}samples_{label}.csv"))

    # The soil_stocks items cover initialisation, baseline and project data.
    # Initialisation runs among MC samples can need different numbers
    # of years, making the statistics of longer spin-up durations unreliable -
    # a warning is printed if >1 initialisation length is present in MC results.
    # We only need the final year before the project starts, which all samples will have.
    for run in ("initialisation", "base", "project"):
        soil_stocks = { key: value
                       for key, value in mc_summary.soil_stocks.items()
                       if key.startswith(f"{run}_")
        }
        if run == "initialisation":
            soil_stocks = {key: value[-1] for key, value in soil_stocks.items()}
        write_mc_summary_csv(
            soil_stocks,
        str(output_dir / f"plot_{code}_{n_samples}samples_soil_{run}.csv"),
        )

    # Tree summaries have one nested dictionary per tree project. Export
    # each project separately so the CSV writer receives its expected
    # flat mapping of column names to yearly arrays.
    for project_summaries, label in [
        (mc_summary.tree_balance, "tree_balance"),
        (mc_summary.tree_stocks,  "tree_stocks"),
    ]:
        for project_number, scenario in enumerate(project_summaries.values(), start=1):
            write_mc_summary_csv(
                scenario,
                str(output_dir / f"plot_{code}_{n_samples}samples_{label}_tree{project_number}.csv"),
            )


def _mean_monthly_climate_std(std_values, climate_values) -> float:
    """Return a metadata-ready mean std, removing floating-point noise."""
    mean_std = float(np.mean(std_values))
    climate_scale = max(1.0, float(np.max(np.abs(climate_values))))
    roundoff_tolerance = 100 * np.finfo(float).eps * climate_scale
    return 0.0 if abs(mean_std) <= roundoff_tolerance else mean_std


def write_mc_metadata(
    output_path: str,
    project_name: str,
    n_samples: int,
    seed: Optional[int],
    soil_model_type: SoilModelType,
    repo_state: str,
    soil_params: SoilParams.SoilParamsData,
    distribution_dict: bool,
    climate,
    climate_data_type,
    climate_sampling_mode: ClimateSamplingMode,
    sample_emission_factors: bool,
    stability_status: str,
) -> None:
    """Write a plain-text summary of what the Monte Carlo run sampled."""
    lines = []
    lines.append("SHAMBA Monte Carlo run metadata")
    lines.append("=" * 40)
    lines.append(f"Run timestamp : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    lines.append(f"Project name  : {project_name}")
    lines.append(f"Soil model    : {soil_model_type.value}")
    lines.append(f"Repo commit   : {repo_state}")
    lines.append(f"Samples       : {n_samples}")
    if seed is None:
        lines.append("Seed          : not set — run is not reproducible")
    else:
        lines.append(f"Seed          : {seed}")

    lines.append("")
    lines.append("Soil & climate")
    lines.append("-" * 30)

    # Soil uncertainty (sigma inferred from Q0.05/Q0.95, matching sampler logic)
    cy0_sigma = (soil_params.Cy0_q95 - soil_params.Cy0_q05) / (2.0 * 1.645)
    clay_sigma = (soil_params.clay_q95 - soil_params.clay_q05) / (2.0 * 1.645)
    lines.append(f"  Soil Cy0  : mean={soil_params.Cy0:.4g}, sigma={cy0_sigma:.4g}"
                 + (" (no uncertainty — fixed value)" if cy0_sigma == 0.0 else ""))
    lines.append(f"  Soil clay : mean={soil_params.clay:.4g}%, sigma={clay_sigma:.4g}"
                 + (" (no uncertainty — fixed value)" if clay_sigma == 0.0 else ""))
    lines.append(f"  Climate data : {climate_data_type}")
    lines.append(f"  Climate sampling : {climate_sampling_mode.value}")
    if isinstance(climate, dict):
        lines.append(f"  Climate data sampled from a set of climate models : "
                     +f"{list(climate.keys())}")
    else:
        temp_std_mean = _mean_monthly_climate_std(
            climate.temperature_std, climate.temperature
        )
        rain_std_mean = _mean_monthly_climate_std(climate.rain_std, climate.rain)
        evap_std_mean = _mean_monthly_climate_std(
            climate.evaporation_std, climate.evaporation
        )
        
        lines.append(f"  Climate Temp : mean monthly std={temp_std_mean:.4g}"
                    + (" (no uncertainty — fixed value)" if temp_std_mean == 0.0 else ""))
        lines.append(f"  Climate Rain : mean monthly std={rain_std_mean:.4g}"
                 + (" (no uncertainty — fixed value)" if rain_std_mean == 0.0 else ""))
        lines.append(f"  Climate evap : mean monthly std={evap_std_mean:.4g}"
                 + (" (no uncertainty — fixed value)" if evap_std_mean == 0.0 else ""))

    lines.append("")
    lines.append("Emission factors sampled")
    lines.append("-" * 30)
    lines.append(f"  {'Yes' if sample_emission_factors else 'No'}")

    lines.append("")
    lines.append("User-defined input distributions")
    lines.append("-" * 30)
    if not distribution_dict:
        lines.append("  None — no distributions file supplied.")
    else:
        lines.append("  Distributions supplied - see validated copy in outputs. \n    If emission factors are to be sampled (see above), \n any emission factor distributions in the user input file will override all default distributions.")
    lines.append("")

    lines.append("Distrubution stability checks")
    lines.append("-" * 30)
    lines.append(stability_status)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
