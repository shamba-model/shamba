"""IPCC emission factor distributions set and helper functions."""

from model.monte_carlo.distribution_handler import DistributionSpec
from model.common.constants import (
    ef_burn_default,
    ef_N_inputs_default,
    combustion_factor_default,
    volatile_frac_organic_fertiliser_default,
    volatile_frac_synthetic_fertiliser_default,
)
from math import log as ln


RELATIVE_EF_BURN_CROP_CH4_STD = 2.0/6.8 # relative standard deviation for ef_burn_crop_CH4 (2.0/6.8 = 29 % of the mean). IPCC 2019 V4, Table 2.5
RELATIVE_EF_BURN_STD = 0.37  # relative standard deviation for other ef_burn parameters (37% of the mean). Incomplete data, expert judgement based on available values.
RELATIVE_CF_CROP_STD = 0.25  # relative standard deviation for combustion_factor_crop (25% of the mean). Incomplete data, expert judgement based on available values. IPCC 2019 V4, Table 2.6. #TODO what happens if a draw is over 1?
RELATIVE_CF_TREE_STD = 0.14/0.74 # relative standard deviation for combustion_factor_tree (0.14 / 0.74 = 19 % of the mean). IPCC 2019 V4, Table 2.6.
EF_N_INPUTS_STD = 0.004/0.01 # relative standard deviation for ef_N_inputs (0.004/0.01 = 40 % of the mean). IPCC 2019 V4, Table 11.3.
TRIANG_VOL_ORG_MIN_ABS = 0
TRIANG_VOL_ORG_MAX_ABS = 0.31  # min & max for triangular distribution of volatile fraction of organic fertiliser, based on available data [0.31, 0.00]
TRIANG_VOL_SYN_MIN_ABS = 0.02
TRIANG_VOL_SYN_MAX_ABS = 0.33  # min & max for triangular distribution of volatile fraction of synthetic fertiliser, based on available data [0.33, 0.02]


MODEL_PARAMETER_DISTRIBUTIONS = {
    "ef_burn_crop_N2O": DistributionSpec(parameter="ef_burn_crop_N2O", distribution="normal", spread_lower=RELATIVE_EF_BURN_STD, spread_upper=RELATIVE_EF_BURN_STD, min_abs=None, max_abs=None),
    "ef_burn_crop_CH4": DistributionSpec(parameter="ef_burn_crop_CH4", distribution="normal", spread_lower=RELATIVE_EF_BURN_CROP_CH4_STD, spread_upper=RELATIVE_EF_BURN_CROP_CH4_STD, min_abs=None, max_abs=None),
    "ef_burn_tree_N2O": DistributionSpec(parameter="ef_burn_tree_N2O", distribution="normal", spread_lower=RELATIVE_EF_BURN_STD, spread_upper=RELATIVE_EF_BURN_STD, min_abs=None, max_abs=None),
    "ef_burn_tree_CH4": DistributionSpec(parameter="ef_burn_tree_CH4", distribution="normal", spread_lower=RELATIVE_EF_BURN_STD, spread_upper=RELATIVE_EF_BURN_STD, min_abs=None, max_abs=None),
    "ef_N_inputs": DistributionSpec(parameter="ef_N_inputs", distribution="normal", spread_lower=0.004/ef_N_inputs_default, spread_upper=0.004/ef_N_inputs_default, min_abs=None, max_abs=None),
    "combustion_factor_crop": DistributionSpec(parameter="combustion_factor_crop", distribution="normal", spread_lower=RELATIVE_CF_CROP_STD, spread_upper=RELATIVE_CF_CROP_STD, min_abs=None, max_abs=None),
    "combustion_factor_tree": DistributionSpec(parameter="combustion_factor_tree", distribution="normal", spread_lower=RELATIVE_CF_TREE_STD, spread_upper=RELATIVE_CF_TREE_STD, min_abs=None, max_abs=None),
    "volatile_frac_synthetic_fertiliser": DistributionSpec(
        parameter="volatile_frac_synthetic_fertiliser", distribution="triangular", spread_lower=None, spread_upper=None, min_abs=TRIANG_VOL_SYN_MIN_ABS, max_abs=TRIANG_VOL_SYN_MAX_ABS
    ),
    "volatile_frac_organic_fertiliser": DistributionSpec(
        parameter="volatile_frac_organic_fertiliser", distribution="triangular", spread_lower=None, spread_upper=None, min_abs=TRIANG_VOL_ORG_MIN_ABS, max_abs=TRIANG_VOL_ORG_MAX_ABS
        ),
    }

# EmissionFactors stores ef_burn and combustion_factor as nested dicts
# (one sub-key per fuel type). MODEL_PARAMETER_DISTRIBUTIONS uses flat keys
# (e.g. "ef_burn_crop_N2O") so the sampler can iterate over individual scalars.
# flatten_model_param_sample converts EmissionFactors → flat dict for sampling;
# expand_model_param_samples converts flat dict → nested dict for EmissionFactors
# construction. Any new ef_burn or combustion_factor parameter must be added in
# both functions and in MODEL_PARAMETER_DISTRIBUTIONS.

def expand_model_param_samples(model_param_sample):
    """Expand a flat sample dict into the nested structure expected by EmissionFactors."""
    model_param_sample_expanded = model_param_sample.copy()
    model_param_sample_expanded["ef_burn"] = {
        param: model_param_sample[f"ef_burn_{param}"]
        for param in ["crop_N2O", "crop_CH4", "tree_N2O", "tree_CH4"]
        }
    model_param_sample_expanded["combustion_factor"] = {
        param: model_param_sample_expanded[f"combustion_factor_{param}"]
        for param in ["crop", "tree"]
    }
    return model_param_sample_expanded

def flatten_model_param_sample(model_param_sample):
    """Flatten an EmissionFactors dict into scalar-keyed form for per-parameter sampling."""
    flat_sample = model_param_sample.copy()
    for param in ["crop_N2O", "crop_CH4", "tree_N2O", "tree_CH4"]:
        flat_sample[f"ef_burn_{param}"] = flat_sample["ef_burn"][param]
    del flat_sample["ef_burn"]
    for param in ["crop", "tree"]:
        flat_sample[f"combustion_factor_{param}"] = flat_sample["combustion_factor"][param]
    del flat_sample["combustion_factor"]
    return flat_sample