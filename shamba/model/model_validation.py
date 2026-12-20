import numpy as np
import os
import warnings
from pathlib import Path
from typing import NamedTuple, Sequence
from statistics import NormalDist
from model.soil_models.soil_model_types import ForwardSoilModelData
from model.common.data_sources.soil import SoilObservations
from model.common import csv_handler
# Soil data prep functions

def validate_and_sort_soil_obs(obs_data: SoilObservations, n_years) -> SoilObservations:
    years = np.asarray(obs_data.year)
    unique_years = np.unique(years)
    if len(unique_years) != len(years):
        # should never happen, as this is caught on csv import in read_soil_table()
        raise ValueError("Multiple SOC observations entries for the same year")
    if len(unique_years) < 2:
        # should never happen, as this is prevented in read_soil_table()
        # (no data exported unless at least two rows)
        raise ValueError("Must be at least 2 different SOC observation years")
    if not np.all(years == years.astype(int)) or not np.all(years <= n_years):
        raise ValueError("Observation years must be integer project years")

    
    q05 = obs_data.q05
    q95 = obs_data.q95
    quantiles_invalid = (q05 is None) != (q95 is None)
    if q05 is not None and q95 is not None:
        quantiles_invalid |= (
            len(q05) != len(years)
            or len(q95) != len(years)
            or np.any(q05 > q95)
        )
    if quantiles_invalid:
        q05 = q95 = None
        warnings.warn(
            "Incomplete quantile data provided for SOC observations, "
            "quantiles have been ignored",
            UserWarning,
        )

    years = years.astype(int)
    order = np.argsort(years)

    return SoilObservations(
        year=years[order],
        soc=obs_data.soc[order],
        q05=None if q05 is None else q05[order],
        q95=None if q95 is None else q95[order],
    )


def calculate_soc_deltas(forward_soil_model, indices_start, indices_end):
    """ Given a set of paired intervals, calculate deltaSOC from a single
    SHAMBA result.
    Assumes that the interval arrays have been validated: 
    they are the same length and no index is outside length of 
    forward_soil_model (i.e. n_years)"""

    tot_soc = np.sum(forward_soil_model.SOC, axis=1) # Excludes IOM, but this never changes

    deltas = []
    for start, end in zip(indices_start, indices_end):
        deltas.append(tot_soc[end] - tot_soc[start])

    diffs = {
        "year_start": indices_start,
        "year_end": indices_end,
        "pred_deltas": np.asarray(deltas)
    }

    return diffs

def calculate_mc_soc_deltas(forward_soil_models, indices_start, indices_end):
    """ Calculate mean and sd for n_samples SOC deltas"""

    diffs = []
    for sample in forward_soil_models:
        diffs.append(calculate_soc_deltas(sample,indices_start, indices_end))

    pred_deltas = np.stack([
    sample["pred_deltas"] for sample in diffs])

    mean_diffs = pred_deltas.mean(axis=0)
    sd_diffs = pred_deltas.std(axis=0)

    diffs = {
        "year_start": diffs[0]["year_start"],
        "year_end": diffs[0]["year_end"],
        "pred_deltas": mean_diffs,
        "pred_deltas_std_dev": sd_diffs
    }


    return diffs

def calculate_obs_diffs(obs_data: SoilObservations, n_years):
    """ Using SOC stock data (from user csv), calculate diffs.
    Assumes all rows should be compared."""
    obs_data = validate_and_sort_soil_obs(obs_data, n_years)

    deltas = []
    delta_std_dev = []
    for i in range(len(obs_data.year)-1):
        deltas.append(obs_data.soc[i+1] - obs_data.soc[i])
        # Assume normal distribution, calculate std_dev from quantiles
        # then use to calculate std_dev for delta
        if obs_data.q95 is not None and obs_data.q05 is not None:
            std_dev_start = (obs_data.q95[i] - obs_data.q05[i]) / (2.0 * 1.645)
            std_dev_end = (obs_data.q95[i+1] - obs_data.q05[i+1]) / (2.0 * 1.645)
            delta_std_dev.append((std_dev_start**2 + std_dev_end**2)**0.5)

    diffs = {
        "year_start": obs_data.year[0:-1], # every year except last one
        "year_end": obs_data.year[1:], # every year except first one
        "obs_deltas": np.asarray(deltas),
        "obs_deltas_std_dev": np.asarray(delta_std_dev)
    }

    return diffs


def compare_model_measured_delta_soc(forward_soil_models: Sequence[ForwardSoilModelData], obs_data: SoilObservations, n_years: int):
    """ Calculate bias and overlap between measured and modelled delta SOC values.
        Overlap requires a distribution for both measured and modelled, therefore
        calculate_overlap = True implies two things are true; it's a Monte Carlo run 
        (so there are multiple forward_soil_models) AND the obs data has quantiles."""
    
    obs_deltas = calculate_obs_diffs(obs_data, n_years)

    is_mc_run = len(forward_soil_models) > 1
    obs_has_std_dev = (len(obs_deltas["obs_deltas_std_dev"]) > 0)

    calculate_overlap = (is_mc_run and obs_has_std_dev)

    if is_mc_run:
        pred_deltas = calculate_mc_soc_deltas(forward_soil_models, obs_deltas["year_start"], obs_deltas["year_end"])
    else:
        pred_deltas = calculate_soc_deltas(forward_soil_models[0], obs_deltas["year_start"], obs_deltas["year_end"])

    soc_deltas = obs_deltas | pred_deltas
    soc_deltas["bias"] = soc_deltas["pred_deltas"] - soc_deltas["obs_deltas"]
    soc_deltas["bias_proportion"] = np.divide(soc_deltas["bias"], 
                                              soc_deltas["obs_deltas"], 
                                               out=np.full_like(soc_deltas["obs_deltas"], np.nan, dtype=float),
                                               where= soc_deltas["obs_deltas"] != 0)

    if calculate_overlap:
        overlap = []
        # in this case, pred_deltas is a list of dictionaries, so needs more handling first
        for i in range(len(soc_deltas["obs_deltas"])):
                if pred_deltas["pred_deltas_std_dev"][i] > 0 and obs_deltas["obs_deltas_std_dev"][i] > 0:
                    pred_dist = NormalDist(mu = pred_deltas["pred_deltas"][i], sigma = pred_deltas["pred_deltas_std_dev"][i])
                    obs_dist = NormalDist(mu = obs_deltas["obs_deltas"][i], sigma = obs_deltas["obs_deltas_std_dev"][i])
                    overlap.append(obs_dist.overlap(pred_dist))
                else:
                    overlap.append(np.nan)
        soc_deltas.update({"overlap": overlap})

    return soc_deltas


def save_comparison_delta_soc(soc_deltas, filepath, filename):

    cols = list(soc_deltas.keys())
    data = np.column_stack(list(soc_deltas.values()))
    
    filepath = Path(os.path.join(filepath,filename))

    csv_handler.print_csv(file_out=filepath, array=data, col_names=cols, print_column=True)
