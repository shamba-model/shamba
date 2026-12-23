#!/usr/bin/python

"""Module holding Climate class."""

import math
import calendar
import os
from model import configuration

import matplotlib.pyplot as plt
from tabulate import tabulate
import numpy as np
from marshmallow import Schema, fields, post_load, ValidationError

from model.common import csv_handler
from model.common.data_sources.climate import get_climate_historical_data, get_climate_forecast_data


def validate_monthly_list_length(lst):
    return ["List length must be a non-zero multiple of 12"] if len(lst) == 0 or len(lst) % 12 != 0 else []


def validate_temperature(values):
    length_errors = validate_monthly_list_length(values)
    value_errors = [
        "Temperature out of expected range or is NaN"
        for val in values
        if val < -100.0 or val > 100.0 or np.isnan(val)
    ]
    errors = length_errors + value_errors
    if errors:
        raise ValidationError(errors)


def validate_rain(values):
    length_errors = validate_monthly_list_length(values)
    value_errors = [
        "Rain out of expected range or is NaN"
        for val in values
        if val < 0 or val > 4000.0 or np.isnan(val)
    ]
    errors = length_errors + value_errors
    if errors:
        raise ValidationError(errors)


def validate_evaporation(values):
    length_errors = validate_monthly_list_length(values)
    value_errors = [
        "Evaporation out of expected range or is NaN"
        for val in values
        if val < 0 or val > 4000.0 or np.isnan(val)
    ]
    errors = length_errors + value_errors
    if errors:
        raise ValidationError(errors)


class ClimateData:
    def __init__(self, temperature, rain, evaporation,
                 temperature_std=None, rain_std=None, evaporation_std=None):
        self.temperature = np.array(temperature)
        self.rain = np.array(rain)
        self.evaporation = np.array(evaporation)
        # Std fields for Monte Carlo uncertainty.
        # Always 12 elements (one per calendar month) regardless of how many years
        # the mean arrays span. Default to zeros when not provided.
        self.temperature_std = np.zeros(12) if temperature_std is None else np.array(temperature_std)
        self.rain_std = np.zeros(12) if rain_std is None else np.array(rain_std)
        self.evaporation_std = np.zeros(12) if evaporation_std is None else np.array(evaporation_std)


class ClimateDataSchema(Schema):
    temperature = fields.List(
        fields.Float, validate=lambda values: validate_temperature(values)
    )
    rain = fields.List(fields.Float, validate=lambda values: validate_rain(values))
    evaporation = fields.List(
        fields.Float, validate=lambda values: validate_evaporation(values)
    )
    # Optional std fields for Monte Carlo uncertainty.
    # Not required — absent means zero uncertainty.
    temperature_std = fields.List(fields.Float, load_default=None)
    rain_std        = fields.List(fields.Float, load_default=None)
    evaporation_std = fields.List(fields.Float, load_default=None)

    @post_load
    def build(self, data, **kwargs):
        return ClimateData(**data)


def from_vectors(temperature, rain, evaporation) -> ClimateData: # TODO: check this is still intended for 1-yr average approaches
    """Construct ClimateData from long vectors. Vectors from API or 
    split-file input can both use this function.

    Accepts a 12 * n_years array per variable. Reshapes to (n_years, 12)
    and computes monthly means and inter-annual stds (ddof=1), mirroring
    the API approach. If n_years == 1, or all years are identical, stds
    are zero.
    """
    n_years = len(temperature) // 12
    temp_arr = np.array(temperature).reshape(n_years, 12)
    rain_arr = np.array(rain).reshape(n_years, 12)
    evap_arr = np.array(evaporation).reshape(n_years, 12)

    temp_mean = np.mean(temp_arr, axis=0)
    rain_mean = np.mean(rain_arr, axis=0)
    evap_mean = np.mean(evap_arr, axis=0)

    if n_years > 1:
        temp_std = np.std(temp_arr, axis=0, ddof=1)
        rain_std = np.std(rain_arr, axis=0, ddof=1)
        evap_std = np.std(evap_arr, axis=0, ddof=1)

        # np.std can leave a tiny floating-point residual for constant decimal
        # values (for example, repeated values of 184.37). Those months have
        # no inter-annual uncertainty, so represent them as exact zeros.
        temp_std[np.all(temp_arr == temp_arr[0], axis=0)] = 0.0
        rain_std[np.all(rain_arr == rain_arr[0], axis=0)] = 0.0
        evap_std[np.all(evap_arr == evap_arr[0], axis=0)] = 0.0
    else:
        temp_std = rain_std = evap_std = np.zeros(12)

    return ClimateData(
        temperature=temp_mean,
        rain=rain_mean,
        evaporation=evap_mean,
        temperature_std=temp_std,
        rain_std=rain_std,
        evaporation_std=evap_std,
    )


def from_location(location, use_climate_api: bool, climate_vectors=None, use_climate_forecast: bool=True) -> dict[ClimateData]: # TODO: fix this bool
    """Construct Climate object for a given location.

    Priority order:
      1. Climate API (if use_climate_api=True and call succeeds)
      2. climate_vectors from split input climate-cover file (temp/rain/evap columns)
      3. Local climate.csv file

    Args:
        location: (latitude, longitude) tuple
        use_climate_api: whether to attempt the climate API
        climate_vectors: optional tuple of (temperature, rain, evaporation)
            arrays from the split _climate_cover_data.csv file
    Returns:
        ClimateData object
    """
    latitude = location[0]
    longitude = location[1]

    if use_climate_api:
        if use_climate_forecast:
            forecast_climate_result = get_climate_forecast_data(latitude=latitude, longitude=longitude)

            if forecast_climate_result is not None:
                models_temp, models_rain, models_evap, climate_models = forecast_climate_result
                for i in range(len(models_evap)):
                    models_evap[i] = models_evap[i] / 0.75
                return {
                    model: ClimateData(
                    temperature= models_temp[i], 
                    rain = models_rain[i],
                    evaporation= models_evap[i])
                    for i, model in enumerate(climate_models)}

        else:
            historical_climate_result = get_climate_historical_data(latitude=latitude, longitude=longitude)

            if historical_climate_result is not None:
                temp, rain, evap = historical_climate_result
                evap = evap / 0.75  # PET → evaporation
                return {"historical API data": from_vectors(temp, rain, evap)}

        print("Climate API unavailable — falling back to local climate data.")

    if climate_vectors is not None:
        return {"user data, split file": from_vectors(*climate_vectors)}

    try:
        return {"user data, single file": from_csv()}
    except ValueError:
        raise ValueError("Climate data not found in API, split input file, or local climate.csv.")


def from_csv(filename="climate.csv") -> ClimateData:
    """Construct Climate object from a csv file.

    Args:
        filename: path to csv file containing climate data
    Returns:
        Climate object
    Raises:
        ValueError: if headers don't contain 'temp', 'rain', and either 'evap' or 'pet'

    """
    data = csv_handler.read_csv(filename)
    headers = np.genfromtxt(
        os.path.join(configuration.INPUT_DIR, filename),
        max_rows=1,
        delimiter=",",
        dtype=None,
        encoding=None,
    )
    headers = np.char.lower(headers)

    try:
        # Check if PET or open-pan evaporation data is present
        has_pet = "pet" in headers
        has_evap = "evap" in headers

        if has_pet and has_evap:
            print("Both 'evap' and 'pet' found in climate data — 'evap' will be used and 'pet' discarded.")
            has_pet = False
        elif not has_pet and not has_evap:
            raise ValueError("Climate data must contain either 'pet' or 'evap'")

        evap_col = "pet" if has_pet else "evap"

        def col(name):
            return data[:, np.where(headers == name)[0][0]].copy()

        temperature = col("temp")
        rain        = col("rain")
        evaporation = col(evap_col)

        if has_pet:
            evaporation /= 0.75

        # Optional std columns: temp_std, rain_std, evap_std
        has_std = "temp_std" in headers
        if has_std:
            temperature_std = col("temp_std")
            rain_std        = col("rain_std")
            evaporation_std = col("evap_std")
            if has_pet:
                evaporation_std /= 0.75
        else:
            temperature_std = np.zeros_like(temperature)
            rain_std        = np.zeros_like(rain)
            evaporation_std = np.zeros_like(evaporation)

        params = {"temperature": temperature, "rain": rain, "evaporation": evaporation}
        errors = ClimateDataSchema().validate(params)
        if errors != {}:
            raise ValueError(str(errors))

        return ClimateData(
            temperature=temperature,
            rain=rain,
            evaporation=evaporation,
            temperature_std=temperature_std,
            rain_std=rain_std,
            evaporation_std=evaporation_std,
        )
    except ValueError as e:
        raise ValueError(f"Error in climate data: {str(e)}")
    except IndexError:
        raise ValueError("Climate data file is not in the correct format.")

def average_climate_models(
    climates: dict[str, ClimateData],
) -> ClimateData:
    if not climates:
        raise ValueError("Cannot average an empty climate dictionary")

    return ClimateData(
        temperature=np.mean(
            [c.temperature for c in climates.values()], axis=0
        ),
        rain=np.mean(
            [c.rain for c in climates.values()], axis=0
        ),
        evaporation=np.mean(
            [c.evaporation for c in climates.values()], axis=0
        ),
        temperature_std=np.std(
            [c.temperature for c in climates.values()], axis=0
        ),
        rain_std=np.std(
            [c.rain for c in climates.values()], axis=0
        ),
        evaporation_std=np.std(
            [c.evaporation for c in climates.values()], axis=0
        ),
    )


def plot(climate):
    """Plot climate data in a matplotlib figure."""

    x_axis = list(range(1, 13))
    fig, ax1 = plt.subplots()
    fig.suptitle("Climate data")

    ax1.bar(x_axis, climate.rain, align="center", ec="k", fc="w")
    ax1.plot(x_axis, climate.evaporation, "k--D")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Rain and evaporation (mm/month)")
    ax1.set_title("Monthly Climate Data")

    ax2 = ax1.twinx()
    ax2.plot(x_axis, climate.temperature, "b-o")
    ax1.set_xlim(0, 13)
    ax2.set_ylabel("Temperature (C)", color="b")

    # Set ax2 to blue to set apart from other axis
    for tl in ax2.get_yticklabels():
        tl.set_color("b")


def print_to_stdout(climate):
    """Print climate data to stdout using tabulate."""

    month_names = [
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "MAY",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "OCT",
        "NOV",
        "DEC",
    ]

    table_title = "CLIMATE DATA"

    # Prepare the data for tabulate
    table_data = [
        [month, f"{temp:.2f}", f"{rain:.2f}", f"{evap:.2f}"]
        for month, temp, rain, evap in zip(
            month_names, climate.temperature, climate.rain, climate.evaporation
        )
    ]

    # Define headers
    headers = ["Month", "Temp. (°C)", "Rain (mm)", "Evap. (mm)"]

    # Print the table using tabulate
    print()  # Newline
    print()  # Newline
    print(table_title)
    print("=" * len(table_title))
    print(
        tabulate(table_data, headers=headers, numalign="center", tablefmt="fancy_grid")
    )


def save(climate, file="climate.csv"):
    """Save climate data to a csv file.
    Default path is in cfg.OUTPUT_DIR with filename 'climate.csv'.

    Args:
        file: name or path to csv file. If only name is given, file
                is put in cfg.INPUT_DIR.

    """
    temperature = climate.temperature
    rain = climate.rain
    evaporation = climate.evaporation
    csv_handler.print_csv(
        file,
        np.transpose([temperature, rain, evaporation]),
        col_names=["temp", "rain", "evap"],
    )
