"""Draw N perturbed input dicts from a base dict and validated distribution specs.

Also provides sample_soil_params() and sample_climate_params() for drawing from
uncertainty stored in SoilParamsData and ClimateData.
"""

import warnings
from typing import Dict, List, Optional, Sequence

import numpy as np
import scipy.stats
import scipy.optimize

from model.monte_carlo.distribution_handler import DistributionSpec
from model.emit import EmissionFactors
from model.monte_carlo.model_parameter_distributions import MODEL_PARAMETER_DISTRIBUTIONS, expand_model_param_samples, flatten_model_param_sample
from model.common.data_handler import get_header_type
import model.soil_params as SoilParams
from model.climate import ClimateData
from model.soil_models.soil_model_params import SoilModelParams

_FRACTION_TYPES = frozenset({"proportion", "scalar proportion"})
_NON_NEGATIVE_TYPES = frozenset({"non-negative float"})


def _effective_spread(
    fraction: float,
    base_mean: float
) -> float:
    """Apply a relative spread fraction to a mean."""
    return abs(base_mean) * fraction

def _is_sample_valid(sample: float, param: str, errors) -> bool:
    """Check if a drawn sample is valid for the parameter type.

    For fraction parameters, the sample must be in [0, 1].
    For non-negative parameters, the sample must be non-negative.
    For other parameters, any real number is valid.

    Args:
        sample: drawn sample value.
        param: parameter name (used to look up its type).

    Returns:
        bool: True if the sample is valid, False otherwise.
    """
    param_type = get_header_type(param)
    if param_type in _FRACTION_TYPES:
        test = (0 <= sample <= 1)
        if not test:
            errors.append(f"Invalid sample {sample} drawn for {param}, which should be between 0 and 1. Reconsider your distribution specification.")
            return test
    if param_type in _NON_NEGATIVE_TYPES:
        test = (0 <= sample)
        if not test:
            errors.append(f"Invalid sample {sample} drawn for {param}, which should at least 0. Reconsider your distribution specification.")
            return test
    return True

def _draw_one(
    spec: DistributionSpec,
    base_mean: float,
    rng: np.random.Generator,
):
    """Draw a single scalar perturbation from the distribution described by spec.

    The return value is an absolute draw in the same units as the base value,
    scaled to the supplied base_mean. The caller is responsible for how the
    draw is applied: climate keys use it to derive a multiplicative ratio;
    non-climate vector parameters call this once per element using each
    element's own value as base_mean, so that the spread scales with the
    local value rather than the vector mean.

    Edge cases
    ----------
    base_mean == 0:
        Relative spread (CV-based) is undefined when the mean is zero. For
        distributions that scale spread as ``base_mean * spread_lower``, the
        effective std collapses to zero regardless of the spread parameter.
        min_abs and max_abs used if applicable, otherwise the draw is 
        deterministic and returns base_mean.

    effective_std == 0 (lognormal):
        ``scipy.stats.lognorm`` with ``scale=0`` is degenerate and raises an
        error. We short-circuit and return ``base_mean`` instead. This also
        avoids a division-by-zero when computing ``effective_sigma = std / mean``.

    Args:
        spec: validated DistributionSpec from distribution_handler.
        base_mean: mean of the base vector (or the scalar base value).
        rng: numpy random Generator for reproducible draws.

    Returns:
        float: a single drawn value.
    """
    param = spec.parameter
    dist = spec.distribution
    sl = spec.spread_lower
    su = spec.spread_upper
    min_abs = spec.min_abs
    max_abs = spec.max_abs

    errors: List[str] = []

    if dist == "normal":
        # Normal: symmetric, mean=base_mean, std=base_mean*spread_lower. If base_mean==0, effective_std==0 and the draw is deterministic.
        effective_std = _effective_spread(sl, base_mean)
        if effective_std == 0.0:
            return base_mean
        sample = float(rng.normal(loc=base_mean, scale=effective_std))
        is_valid = _is_sample_valid(sample, param, errors)
        if is_valid:
            return sample

    if dist == "truncated_normal":
        # Truncated normal: mean=base_mean, std=base_mean*spread_lower, truncated at min_abs & max_abs.
        # If base_mean==0, effective_std==0 and the draw is deterministic.
        # NB a and b are normalised to loc and scale, not absolute values. See scipy.stats.truncnorm docs.
        # "truncated at a and b standard deviations from loc" - to truncate at a_trunc and b_trunc: a, b = (a_trunc - loc) / scale, (b_trunc - loc) / scale
        effective_std = _effective_spread(sl, base_mean)
        if effective_std == 0.0:
            return base_mean
        a = (min_abs - base_mean) / effective_std if min_abs is not None else -np.inf
        b = (max_abs - base_mean) / effective_std if max_abs is not None else np.inf
        sample = float(scipy.stats.truncnorm.rvs(a=a, b=b, loc=base_mean, scale=effective_std, random_state=rng))
        if _is_sample_valid(sample, param, errors):
            return sample

    if dist == "lognormal":
        effective_sigma = sl
        if base_mean == 0.0 or effective_sigma == 0.0:
            return base_mean
        sample = float(scipy.stats.lognorm.rvs(s=effective_sigma, scale=base_mean, random_state=rng))
        if _is_sample_valid(sample, param, errors):
            return sample

    if dist == "uniform":
        if min_abs is not None and max_abs is not None:
            low = min_abs
            high = max_abs
        else:
            effective_lower_hw = sl * base_mean
            effective_upper_hw = su * base_mean
            low = base_mean - effective_lower_hw
            high = base_mean + effective_upper_hw
        sample = float(rng.uniform(low=low, high=high))
        if _is_sample_valid(sample, param, errors):
            return sample

    if dist == "triangular":
        if min_abs is not None and max_abs is not None:
            low = min_abs
            high = max_abs
        else:
            effective_lower_hw = sl * base_mean
            effective_upper_hw = su * base_mean
            low = base_mean - effective_lower_hw
            high = base_mean + effective_upper_hw
        # scipy.stats.triang: c is the fractional position of the mode within [low, high]
        if low <= base_mean <= high:
            width = high - low
            if width == 0.0:
                return base_mean
            c = (base_mean - low) / width
            sample = float(scipy.stats.triang.rvs(c=c, loc=low, scale=width, random_state=rng))
            if _is_sample_valid(sample, param, errors):
                return sample
        else:
            errors.append(f"Mean ({base_mean}) is not within the range of the triangular distribution (max = {high}, min = {low})")

    if dist == "skew_normal":
        # The skewnorm distribution has three parameters (a, loc, scale):
        # - E[X]   = loc + scale * delta * sqrt(2/pi)      where delta = a / sqrt(1 + a^2)
        # - Var[X] = scale^2 * (1 - 2*delta^2/pi)

        # We target:
        # - Mean = E[X]   ≈ base_mean
        # - SD = sqrt(Var[X]) ≈ base_mean * spread_upper
        # - a = spread_lower
        a = sl
        delta = a / (1 + a**2)**0.5

        effective_stddev = _effective_spread(su, base_mean)
        scale = effective_stddev / ((1 - (2/ np.pi)*delta**2)**0.5)

        loc = base_mean - scale * delta * (2/ np.pi)**0.5

        sample = float(scipy.stats.skewnorm.rvs(a=a, loc=loc, scale=scale, random_state=rng))

        if _is_sample_valid(sample, param, errors):
            return sample

    if dist == "beta":
        # spread_lower = α, spread_upper = β, (mean = α / α + β, not applied) parameters taken directly from literature.
        # Domain is naturally [0, 1]; moved/stretched by loc/scale.
        # min_abs = loc, shifts distribution
        # max_abs - min_abs = scale, stretches distribution
        loc = 0
        scale = 1
        if min_abs is not None:
            loc = min_abs
            if max_abs is not None:
                scale = max_abs - min_abs
        sample = float(scipy.stats.beta.rvs(a=sl, b=su, loc = loc, scale = scale, random_state=rng))
        if _is_sample_valid(sample, param, errors):
            return sample

    if len(errors) > 0:
        return errors
    else:
        return [ValueError(f"Unsupported distribution: '{dist}'")]  # should never reach here


def draw_samples(
    base_input_dict: Dict,
    distributions: Dict[str, DistributionSpec],
    n_samples: int,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
) -> List[Dict]:
    """Draw N perturbed copies of base_input_dict.

    For vector parameters, one draw is made independently per element using
    that element's own value as the local base. This means the spread scales
    with the local value: a 20% CV on crop yields of [5.0, 6.0, 7.0] gives
    stds of [1.0, 1.2, 1.4] respectively — higher-yield years have wider
    absolute uncertainty but the same relative uncertainty.

    Climate keys (temp, rain, evap) are the exception: a single multiplicative
    scalar is drawn from the vector mean and applied to the whole monthly vector,
    preserving the seasonal structure. A climate uncertainty of 10% shifts all
    months up or down together rather than perturbing each month independently.

    The base dict is never mutated.

    Args:
        base_input_dict: validated input dict for the run.
        distributions: dict of parameter name → DistributionSpec (from load_distributions).
        n_samples: number of samples to draw.
        seed: optional integer seed for reproducibility. Ignored if rng is provided.
        rng: optional numpy Generator. If supplied, it is used directly (and
            seed is ignored), allowing the caller to thread a single RNG across
            multiple sampling steps.

    Returns:
        list of n_samples dicts, each a perturbed copy of base_input_dict.
    """
    if rng is None:
        rng = np.random.default_rng(seed)
    samples = []
    errors = []

    for _ in range(n_samples):
        sample = dict(base_input_dict)  # shallow copy — scalars and arrays unchanged

        for param, spec in distributions.items():
            base_value = base_input_dict[param]
            arr = np.asarray(base_value, dtype=float)
            # Draw independently per element, scaling spread to each element's
            # own value. This preserves the relative uncertainty across years:
            # a 20% CV on [5, 6, 7] gives stds of [1.0, 1.2, 1.4].
            perturbed = []
            for elem in arr.ravel():
                one_sample = _draw_one(spec, float(elem), rng)
                if isinstance(one_sample, float):
                    perturbed.append(one_sample)
                else:
                    perturbed.append(np.nan)
                    errors.extend(str(error) for error in one_sample)
                        
            perturbed = np.asarray(perturbed).reshape(arr.shape)
            sample[param] = perturbed

        samples.append(sample)
    if len(errors) > 0:
        raise ValueError("\n".join(errors))
    return samples


def sample_soil_params(
    soil: SoilParams.SoilParamsData,
    n_samples: int,
    rng: np.random.Generator,
) -> List[SoilParams.SoilParamsData]:
    """Draw N SoilParamsData objects from the uncertainty stored in a SoilParamsData.

    Fits a normal distribution to the stored quantiles:
      sigma = (q95 - q05) / (2 * 1.645)
    If q05 == q95 == mean, sigma = 0 and all samples equal the mean.

    Cy0 is clipped to >= 0; clay is clipped to [0, 100]. All other fields are
    copied unchanged from the original soil object.

    Args:
        soil: SoilParamsData object with Cy0, clay and their quantile fields.
        n_samples: number of samples to draw.
        rng: numpy random Generator.

    Returns:
        list of n_samples SoilParamsData objects with perturbed Cy0 and clay.
    """
    # Infer sigma from Q0.05/Q0.95 (1.645 is the z-score for the 95th percentile).
    cy0_sigma = (soil.Cy0_q95 - soil.Cy0_q05) / (2.0 * 1.645)
    clay_sigma = (soil.clay_q95 - soil.clay_q05) / (2.0 * 1.645)

    if cy0_sigma == 0.0:
        cy0_draws = np.full(n_samples, soil.Cy0)
    else:
        cy0_draws = rng.normal(loc=soil.Cy0, scale=cy0_sigma, size=n_samples)
        cy0_draws = np.clip(cy0_draws, 0.0, None)

    if clay_sigma == 0.0:
        clay_draws = np.full(n_samples, soil.clay)
    else:
        clay_draws = rng.normal(loc=soil.clay, scale=clay_sigma, size=n_samples)
        clay_draws = np.clip(clay_draws, 0.0, 100.0)

    samples = []
    for i in range(n_samples):
        cy0 = float(cy0_draws[i])
        ceq = 1.25 * cy0
        iom = 0.049 * ceq**1.139
        samples.append(
            SoilParams.SoilParamsData(
                Cy0=cy0,
                clay=float(clay_draws[i]),
                depth=soil.depth,
                Ceq=ceq,
                iom=iom,
                Cy0_q05=soil.Cy0_q05,
                Cy0_q95=soil.Cy0_q95,
                clay_q05=soil.clay_q05,
                clay_q95=soil.clay_q95,
            )
        )
    return samples


def sample_climate_params(
    climate,
    n_samples: int,
    rng: np.random.Generator,
) -> List[ClimateData]:
    """Draw N climate parameter dicts from the uncertainty stored in ClimateData.
    Only used for long climate-cover.csv data. MC sampling for API data uses
    sample_climate_forecast().
    ClimateData reaching this always holds monthly means and stds. Draws one value
    per month from Normal(mean[m], std[m]). Rain and evaporation are clipped to
    >= 0. If all stds are 0, all samples equal the means.

    Args:
        climate: ClimateData object. All fields are monthly arrays.
        n_samples: number of samples to draw.
        rng: numpy random Generator.

    Returns:
        list of n_samples ClimateData objects with perturbed climate parameters.
    """
    temp_mean, temp_std = climate.temperature, climate.temperature_std
    rain_mean, rain_std = climate.rain, climate.rain_std
    evap_mean, evap_std = climate.evaporation, climate.evaporation_std

    results = []
    deficit_count = 0
    for _ in range(n_samples):
        if np.all(temp_std == 0.0):
            temp_draw = temp_mean.copy()
        else:
            temp_draw = temp_mean.copy()
            random_temp_quantile = rng.uniform(0,1)
            mask = np.where(temp_std != 0)
            temp_draw[mask] = scipy.stats.norm.ppf(random_temp_quantile,loc=temp_mean[mask], scale=temp_std[mask])

        if np.all(rain_std == 0.0):
            rain_draw = rain_mean.copy()
        else:
            rain_draw = rain_mean.copy()
            random_rain_quantile = rng.uniform(0,1)

            mask = np.where(rain_std !=0)
            rain_draw[mask] = scipy.stats.norm.ppf(
                random_rain_quantile,
                loc=rain_mean[mask],
                scale=rain_std[mask],)
            
            rain_draw = np.clip(rain_draw, 0.0, None)
            

        if np.all(evap_std == 0.0):
            evap_draw = evap_mean.copy()
        else:
            evap_draw = evap_mean.copy()
            random_evap_quantile = rng.uniform(0,1)

            mask = np.where(evap_std !=0)
            evap_draw[mask] = scipy.stats.norm.ppf(
                random_evap_quantile,
                loc=evap_mean[mask],
                scale=evap_std[mask],)
            
            evap_draw = np.clip(evap_draw, 0.0, None)
            

        deficit = rain_draw - evap_draw
        if np.all(deficit <= 0):
            deficit_count += 1

        results.append(ClimateData(
            temperature=temp_draw,
            rain=rain_draw,
            evaporation=evap_draw,
            temperature_std=temp_std,
            rain_std=rain_std,
            evaporation_std=evap_std,
        ))
    if deficit_count > 0:
        warnings.warn(
            f"{deficit_count} of {n_samples} climate samples have rainfall <= evaporation for all months. "
            "This may indicate unrealistic climate draws; consider reviewing the climate data and uncertainty.",
            UserWarning,
            stacklevel=2,
        )
    return results

def sample_climate_forecast(
        climate: Dict[str, ClimateData],
        n_samples: int,
        rng: np.random.Generator,
    ) -> List[ClimateData]:
    """Draw N climate parameter dicts from the available models' data.

    Args:
        climate: list of ClimateData objects
        n_samples: number of samples to draw.
        rng: numpy random Generator.

    Returns:
        list of n_samples ClimateData objects with perturbed climate parameters.
    """
    models = tuple(climate.values())
    if not models:
        raise ValueError("Cannot sample from an empty climate dictionary")

    num_models = len(models)
  
    results = []
    deficit_count = 0
    for _ in range(n_samples):
        # Draw one model
        random_model_index = rng.integers(num_models)
        draw = models[random_model_index]
        # Add to list of samples
        results.append(draw)
        deficit = draw.rain - draw.evaporation
        if np.all(deficit <= 0):
            deficit_count += 1

    if deficit_count > 0:
        warnings.warn(
            f"{deficit_count} of {n_samples} climate samples have rainfall <= evaporation for all months. "
            "This may indicate unrealistic climate draws; consider reviewing the climate data and uncertainty.",
            UserWarning,
            stacklevel=2,
        )
    return results


def sample_soil_model_params(
    base: SoilModelParams,
    distributions: Dict[str, DistributionSpec],
    key_prefix: str,
    n_samples: int,
    rng: np.random.Generator,
) -> List[SoilModelParams]:
    """Draw N soil-model parameter objects from a base object and matching distributions.

    Shared engine for every soil model's parameter NamedTuple (currently
    RothCParams; ExampleSoilModelParams has no fields, so it always returns
    copies of base unchanged). Each field is perturbed only if `distributions`
    has a matching `{key_prefix}_{field}` entry; fields without one keep their
    base value in every sample. If `distributions` is empty, returns
    n_samples copies of `base`.

    Args:
        base: soil-model parameter object (e.g. RothCParams()) holding the
            central (default or user-supplied) values.
        distributions: mapping of "{key_prefix}_{field}" to DistributionSpec.
        key_prefix: distribution-key prefix for this soil model (e.g. "roth_c").
        n_samples: number of samples to draw.
        rng: numpy random Generator.

    Returns:
        list of n_samples soil-model parameter objects, same type as `base`,
        with any distributed fields perturbed.
    """
    base_dict = base._asdict()
    field_specs = {
        field: distributions[key]
        for field in base_dict
        if (key := f"{key_prefix}_{field}") in distributions
    }

    samples = []
    for _ in range(n_samples):
        sample = dict(base_dict)
        for field, spec in field_specs.items():
            sample[field] = _draw_one(spec, float(base_dict[field]), rng)
        samples.append(type(base)(**sample))
    return samples


def sample_species_params(
    base_params: Dict[int, Dict],
    distributions: Dict[str, DistributionSpec],
    param_fields: Sequence[str], # guarantees order, len(), and indexing/slicing, but not mutation
    key_prefix: str,
    n_samples: int,
    rng: np.random.Generator,
) -> List[Dict[int, Dict]]:
    """Draw N perturbed copies of a species-lookup dict.

    Shared engine for every species-lookup table (tree, crop, biomass pool) — they all
    share the same `Dict[int, Dict]` shape, keyed by species code (Sc), differing
    only in which fields are eligible for sampling and what prefix disambiguates
    their distribution keys. See TREE_SPECIES_PARAM_FIELDS (tree_params.py),
    CROP_SPECIES_PARAM_FIELDS (crop_params.py), and BIOMASS_POOL_PARAM_FIELDS
    (tree_model.py) for the field lists, and their matching DIST_KEY_PATTERNs for
    the key prefixes ("tree_", "crop_", "pool_").

    `base_params` is keyed by species code (Sc), as returned by the species-lookup
    table's own load_*_species_data(). For each species, a field is perturbed
    only if `distributions` has a matching `{key_prefix}_{field}_sp{Sc}` entry;
    species/fields without one keep their CSV central value in every sample. The
    key prefix disambiguates fields (e.g. root_to_shoot) shared across
    species-lookup tables with independently-numbered species codes.

    Returns:
        list of n_samples dicts, each a full copy of `base_params` with any
        distributed fields perturbed.
    """
    # Resolve, once, which (species, field) pairs actually have a distribution.
    species_param_specs: Dict[int, Dict[str, DistributionSpec]] = {
        sc: {
            param: distributions[key]
            for param in param_fields
            if (key := f"{key_prefix}_{param}_sp{sc}") in distributions
        }
        for sc in base_params
    }

    samples = []
    for _ in range(n_samples):
        sample = {sc: dict(species) for sc, species in base_params.items()}
        for sc, param_specs in species_param_specs.items():
            for param, spec in param_specs.items():
                arr = np.asarray(base_params[sc][param], dtype=float)
                # For biomass-pool fields, arr holds one value per pool (leaf/branch/
                # stem/croot/froot, tree_model._BIOMASS_POOLS order). One distribution
                # key (e.g. pool_alloc_sp2) perturbs all 5 independently from the same
                # distribution spec — each pool draws its own random value around its
                # own base, not a shared draw.
                perturbed = np.array([_draw_one(spec, float(elem), rng) for elem in arr.ravel()])
                sample[sc][param] = perturbed.reshape(arr.shape)
        samples.append(sample)

    return samples

def sample_model_params(
    n_samples: int,
    seed: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    base_model_params: EmissionFactors = EmissionFactors(),
    distribution_dict: Dict[str, DistributionSpec] = MODEL_PARAMETER_DISTRIBUTIONS,
) -> List[EmissionFactors]:
    """Draw N model parameter dicts from the uncertainty stored in ModelParamsData.

    Args:
        base_model_params: EmissionFactors namedtuple with default model parameters.
        n_samples: number of samples to draw.
        seed: optional integer seed for reproducibility.
        rng: numpy random Generator (overrides seed if supplied).
        distribution_dict: mapping of parameter name to DistributionSpec.

    Returns:
        list of n_samples EmissionFactors namedtuples with perturbed model parameters.
    """

    if rng is None:
        rng = np.random.default_rng(seed)
    
    flat_base = flatten_model_param_sample(base_model_params._asdict())
    samples = []

    for _ in range(n_samples):
        sample = flat_base.copy()
        for param, spec in distribution_dict.items():
            base_value = flat_base[param]
            arr = np.asarray(base_value, dtype=float)

            perturbed = np.array([_draw_one(spec, float(elem), rng) for elem in arr.ravel()])
            perturbed = perturbed.reshape(arr.shape)

            sample[param] = perturbed
        expanded_sample = expand_model_param_samples(sample)    
        samples.append(EmissionFactors(
            ef_burn=expanded_sample["ef_burn"],
            ef_N_inputs=float(expanded_sample["ef_N_inputs"]),
            combustion_factor=expanded_sample["combustion_factor"],
            volatile_frac_organic_fertiliser=float(expanded_sample["volatile_frac_organic_fertiliser"]),
            volatile_frac_synthetic_fertiliser=float(expanded_sample["volatile_frac_synthetic_fertiliser"]),
        ))
    
    
    return samples