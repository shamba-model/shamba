"""Read and validate a user-supplied distributions CSV file for Monte Carlo sampling."""

import warnings
from typing import Dict, List, Optional, NamedTuple

import numpy as np
import pandas as pd

from model.tree_params import TREE_SPECIES_DIST_KEY_PATTERN
from model.crop_params import CROP_SPECIES_DIST_KEY_PATTERN
from model.tree_model import BIOMASS_POOL_DIST_KEY_PATTERN
from model.soil_models.soil_model_params import ROTH_C_DIST_KEYS
from model.common.data_handler import get_header_type


SUPPORTED_DISTRIBUTIONS = frozenset({
    "normal",
    "truncated_normal",
    "lognormal",
    "uniform",
    "triangular",
    "skew_normal",
    "beta",
})

# These distributions take a single spread value: spread_lower must equal spread_upper.
_SYMMETRIC_SPREAD_DISTS = frozenset({
    "normal",            # spread is CV (σ/μ); symmetric around base
    "truncated_normal",  # same CV as normal; asymmetry is fixed (truncated at 0, not user-controlled)
    "lognormal",         # spread is the σ shape parameter; median = base, right-skewed by construction.
})

# these distributions can be calculated using min/max_abs alone, without any spread values
_CAN_HAVE_NO_SPREAD_VALUES = frozenset({
    "uniform",
    "triangular",
})

DISCRETE_DATATYPES = frozenset({
    "scalar integer",
    "non-negative scalar integer",
    "positive scalar integer",
    "scalar binary",
    "integer",
    "non-negative integer",
    "binary",
})

CONTINUOUS_DATATYPES = frozenset({
    "scalar float",
    "scalar proportion",
    "float",
    "non-negative float",
    "proportion",
})

class DistributionSpec(NamedTuple):
    """Validated specification for a single parameter distribution.

    The sampler uses this to construct the actual scipy frozen distribution,
    applying the min_abs floor against the base value at draw time.
    """
    parameter: str
    distribution: str
    spread_lower: Optional[float]
    spread_upper: Optional[float]
    min_abs: Optional[float]
    max_abs: Optional[float]


def _parse_float(value, label: str, errors: list) -> Optional[float]:
    """Parse a float from a CSV cell; append to errors and return None on failure."""
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        errors.append(f"{label} must be a number.")
        return None
    if not np.isfinite(parsed):
        errors.append(f"{label} must be a finite number.")
        return None
    return parsed


from .model_parameter_distributions import MODEL_PARAMETER_DISTRIBUTIONS #TODO: solve circular import - the names assoc with distributions aren't listed anywhere else
def _is_non_management_parameter(parameter: str) -> bool:
    """True for roth_c_{field}/tree_{field}_sp{N}/crop_{field}_sp{N}/pool_{field}_sp{N} keys.

    These are not looked up in base_input_dict — runner.py's
    _partition_distributions() routes them to sample_soil_model_params() or
    sample_species_params() instead, each checking its own base values
    (RothCParams()/the relevant species-lookup table) at draw time.
    """
    return (
        parameter in ROTH_C_DIST_KEYS
        or bool(TREE_SPECIES_DIST_KEY_PATTERN.match(parameter))
        or bool(CROP_SPECIES_DIST_KEY_PATTERN.match(parameter))
        or bool(BIOMASS_POOL_DIST_KEY_PATTERN.match(parameter))
        or parameter in MODEL_PARAMETER_DISTRIBUTIONS
    )


def load_distributions(
    path: str,
    base_input_dict: Dict,
) -> Dict[str, DistributionSpec]:
    """Read and validate a distributions CSV file.

    CSV columns (header row required):
        parameter      — name of the input dict key to perturb
        distribution   — one of: normal, truncated_normal, lognormal, uniform,
                         triangular, skew_normal, beta
        spread_lower   — lower spread parameter (distribution-specific meaning)
        spread_upper   — upper spread parameter (must equal spread_lower for
                         some distributions)
        min_abs        — optional absolute floor on the value
        max_abs        — optional absolute ceiling on the value

    ----- How distributions csv values are applied:
    - normal:   spread_lower is relative standard deviation (= spread_upper). 
                min_abs and max_abs not supported
    - uniform:  min_abs and max_abs are absolute bounds and prioritised if present. 
                spread_lower and spread_upper are relative bounds 
                (mean x (1 + spread_upper)= upper bound & 
                    mean x (1 - spread_lower)= lower bound)
    - triangular:   as Uniform, with mean assumed to be the mode
    - truncated_normal:  spread_lower is relative standard deviation (= spread_upper).
                    truncated at min_abs and max_abs
                    min_abs = absolute lower bound, max_abs = absolute upper bound
    - beta:     "spread_lower" = alpha parameter
                "spread_upper" = beta parameter
                Optional:
                min_abs = lower bound (shifts the distribution away from [0,1])
                max_abs - min_abs = scale (stretches the distribution away from [0,1])
    - skew_normal:   "spread_lower" = skew parameter
                    spread_upper = relative standard deviation
    - lognormal:    spread_lower is log-space sigma (SD of log(X)) (= spread_upper).
                    min_abs and max_abs not supported
    -----

    For single-spread distributions (normal, truncated_normal, lognormal),
    spread_lower and spread_upper must be equal.

    All errors are collected and raised together as a single ValueError.
    Warnings are emitted via warnings.warn() for edge cases that are valid but
    potentially unintentional.

    Args:
        path: path to the distributions CSV file.
        base_input_dict: the validated merged input dict for the run. Used to
            check parameter names exist and to inspect base values for warnings.

    Returns:
        dict mapping parameter name → DistributionSpec for rows that passed
        validation. Only returned if there are no errors across all rows.

    Raises:
        ValueError: if the file cannot be read, required columns are missing,
            or any row fails validation. All errors reported together.
    """

    # Read distributions file
    try:
        df = pd.read_csv(path)
    except Exception as e:
        raise ValueError(f"Could not read distributions file '{path}': {e}")

    # --- Validate required columns are present ---

    # Check for descriptive columns first, so we can report missing columns before checking values.
    basic_cols = {"parameter", "distribution"}
    missing_cols = basic_cols - set(df.columns)
    if missing_cols:
        raise ValueError(
            "Distributions file is missing required columns: "
            + ", ".join(sorted(missing_cols))
        )

    # Check all reported distribution types are supported.
    reported_distributions = set(df["distribution"].dropna().str.strip().str.lower())
    unknown_distributions = reported_distributions - SUPPORTED_DISTRIBUTIONS
    if unknown_distributions:
        raise ValueError(
            "Distributions file contains unsupported distribution types: "
            + ", ".join(sorted(unknown_distributions))
            + f". Supported types are: {', '.join(sorted(SUPPORTED_DISTRIBUTIONS))}."
        )

    # If only distributions that can be calculated from min_abs/max_abs are present, then spread_lower/spread_upper are optional. Otherwise, they are required.
    if set(df["distribution"].dropna().str.strip().str.lower()).issubset(_CAN_HAVE_NO_SPREAD_VALUES):
        # If only these distributions are present, the user should provide either min_abs/max_abs or spread_lower/spread_upper, but not necessarily both. 
        # If both are provided, the spread values will be ignored -> see warnings in the validation loop below.
        absolute_required_cols = {"parameter", "distribution", "min_abs", "max_abs"}
        relative_required_cols = {"parameter", "distribution", "spread_lower", "spread_upper"}
        missing_absolute_cols = absolute_required_cols - set(df.columns)
        missing_relative_cols = relative_required_cols - set(df.columns)
        if missing_absolute_cols and missing_relative_cols:
            raise ValueError(
                "Distributions file is missing required columns for the present distribution types: "
                + ", check which of these columns you are missing: "
                + ", ".join(sorted(missing_absolute_cols.union(missing_relative_cols)))
            )
        pass
    else:
        required_cols = {"parameter", "distribution", "spread_lower", "spread_upper"}
        missing_cols = required_cols - set(df.columns)
        if missing_cols:
            raise ValueError(
                "Distributions file is missing required columns: "
                + ", ".join(sorted(missing_cols))
        )

    # --- Validate distribution data, by row ---
    all_errors: List[str] = []
    specs: Dict[str, DistributionSpec] = {}

    list_parameters = df["parameter"].dropna().str.strip()
    duplicate_parameters = set(
        list_parameters[list_parameters.duplicated(keep=False)]
    )
    if duplicate_parameters:
        all_errors.append(
            "Distributions file contains duplicate parameter rows: "
            + ", ".join(sorted(duplicate_parameters))
        )

    for idx, row in df.iterrows():
        parameter = str(row["parameter"]).strip()
        row_label = f"Row {idx + 2} (parameter '{parameter}')"
        row_errors: List[str] = []
        parameter_is_known = True

        # --- Validate parameter name is known to SHAMBA ---
        if parameter in base_input_dict:
            pass  # parameter is known
        elif not _is_non_management_parameter(parameter):
            row_errors.append(
                f"{row_label}: '{parameter}' is not a recognised input parameter."
            )
            parameter_is_known = False

        # --- Validate distribution type is supported ---
        distribution = str(row["distribution"]).strip().lower()

        if distribution not in SUPPORTED_DISTRIBUTIONS:
            row_errors.append(
                f"{row_label}: '{distribution}' is not a supported distribution. "
                f"Choose from: {', '.join(sorted(SUPPORTED_DISTRIBUTIONS))}."
            )
            # Can't do distribution-specific checks without a valid type.
            all_errors.extend(row_errors)
            continue
                
        # --- Validate numeric fields are present and numeric ---

        min_abs: Optional[float] = None
        if "min_abs" in df.columns and pd.notna(row.get("min_abs")):
            min_abs = _parse_float(row["min_abs"], f"{row_label}: min_abs", row_errors)

        max_abs: Optional[float] = None
        if "max_abs" in df.columns and pd.notna(row.get("max_abs")):
            max_abs = _parse_float(row["max_abs"], f"{row_label}: max_abs", row_errors)
        
        if min_abs is not None and max_abs is not None and min_abs > max_abs:
            row_errors.append(
                f"{row_label}: min_abs ({min_abs}) exceeds max_abs ({max_abs})."
            )

        if distribution in _CAN_HAVE_NO_SPREAD_VALUES:
            if "spread_lower" in df.columns and pd.notna(row.get("spread_lower")):
            # For uniform and triangular, spread_lower/spread_upper are optional if min_abs/max_abs are provided.
                spread_lower = _parse_float(row["spread_lower"], f"{row_label}: spread_lower", row_errors)
            else:
                spread_lower = None
            if "spread_upper" in df.columns and pd.notna(row.get("spread_upper")):
                spread_upper = _parse_float(row["spread_upper"], f"{row_label}: spread_upper", row_errors)
            else:
                spread_upper = None
            if any(v is None for v in (spread_lower, spread_upper)) and any(v is None for v in (min_abs, max_abs)):
                row_errors.append(
                    f"{row_label}: '{distribution}' requires either "
                    "spread_lower/spread_upper or min_abs/max_abs to be provided."
                )
        else:
            spread_lower = _parse_float(row["spread_lower"], f"{row_label}: spread_lower", row_errors)
            raw_spread_upper = row["spread_upper"]
            if distribution in _SYMMETRIC_SPREAD_DISTS and pd.isna(raw_spread_upper):
                spread_upper = spread_lower
            else:
                spread_upper = _parse_float(
                    raw_spread_upper,
                    f"{row_label}: spread_upper",
                    row_errors,
                )

        # --- Validate datatype compatibility at high level ---

        header_type = get_header_type(parameter) if parameter_is_known else None

        if header_type in DISCRETE_DATATYPES:
            row_errors.append(f"{row_label}: this is a discrete datatype that cannot be sampled.")
        
        if header_type == "non-negative float" and ((min_abs is not None and min_abs < 0) or (max_abs is not None and max_abs < 0)):
            if distribution in _CAN_HAVE_NO_SPREAD_VALUES:
                row_errors.append(f"{row_label}: this is a non-negative float datatype, but min_abs or max_abs is negative.")
            else: # If the distribution is not one that can be calculated from min_abs/max_abs alone, we can still proceed with a warning.
                warnings.warn(
                    f"{row_label}: this is a non-negative float datatype, but min_abs or max_abs is negative. They will be ignored.",
                    UserWarning,
                    stacklevel=2,
                )
                min_abs = None if min_abs is not None and min_abs < 0 else min_abs
                max_abs = None if max_abs is not None and max_abs < 0 else max_abs

        # --- Validate spread values ---

        if spread_lower is not None and spread_lower <= 0 and distribution != "skew_normal": # skew_normal is the only distribution that allows negative spread_lower (for left skew)
            row_errors.append(f"{row_label}: spread_lower must be greater than 0.")
        if spread_upper is not None and spread_upper <= 0:
            row_errors.append(f"{row_label}: spread_upper must be greater than 0.")
        if distribution in _SYMMETRIC_SPREAD_DISTS and all(v is not None for v in (spread_lower, spread_upper)):
            if abs(spread_lower - spread_upper) > 1e-9:
                row_errors.append(
                    f"{row_label}: '{distribution}' is symmetric — spread_lower and "
                    f"spread_upper must be equal. Use 'skew_normal' for an asymmetric distribution."
                    )


        # --- Warnings (only if no errors so far for this row) ---
        if (
            not row_errors
            and (min_abs is not None or max_abs is not None)
            and distribution in ("normal", "skew_normal", "lognormal")
        ):
            min_abs = None
            max_abs = None
            warnings.warn(
                f"{row_label}: absolute bounds are not supported for {distribution} and will be ignored. "
                f"Use 'truncated_normal' or 'triangular' instead.",
                UserWarning,
                stacklevel=2,
            )
        if (
            not row_errors
            and (min_abs is None and max_abs is not None)
            and distribution in ("beta")
        ):
            max_abs = None
            warnings.warn(
                f"{row_label}: max_abs without min_abs is not supported for {distribution} and will be ignored.",
                UserWarning,
                stacklevel=2,
            )

        if not row_errors:

            if distribution in _CAN_HAVE_NO_SPREAD_VALUES:
                if min_abs is not None and max_abs is not None and (spread_lower is not None or spread_upper is not None):
                    warnings.warn(
                        f"{row_label}: '{distribution}' can be calculated using min_abs and max_abs alone, "
                        f"without any spread values. Spread values will be ignored.",
                        UserWarning,
                        stacklevel=2,
                )

            if parameter == "temp" and min_abs is None:
                warnings.warn(
                    f"{row_label}: 'temp' uses a relative spread, but temperature can "
                    f"be near 0°C where relative spread is physically odd. "
                    f"Consider adding a min_abs floor (e.g. 1.0°C).",
                    UserWarning,
                    stacklevel=2,
                )

        all_errors.extend(row_errors)
        if not row_errors:
            specs[parameter] = DistributionSpec(
                parameter=parameter,
                distribution=distribution,
                spread_lower=spread_lower,
                spread_upper=spread_upper,
                min_abs=min_abs,
                max_abs=max_abs
            )

    if all_errors:
        raise ValueError(
            "Errors in distributions file:\n"
            + "\n".join(f"  - {e}" for e in all_errors)
        )

    return specs
