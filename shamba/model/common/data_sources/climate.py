import numpy as np
from datetime import datetime
from collections import defaultdict
import requests
import socket
import time
from typing import List, Any, Dict, Optional, Tuple

from model.common.data_sources.helpers import return_none_on_exception

MONTHS_COUNT = 12

ARCHIVE_API_URL = "https://archive-api.open-meteo.com/v1/archive"
CLIMATE_API_URL = "https://climate-api.open-meteo.com/v1/climate"
CLIMATE_MODELS = [
    "CMCC_CM2_VHR4",
    "FGOALS_f3_H",
    "HiRAM_SIT_HR",
    "MRI_AGCM3_2_S",
    "EC_Earth3P_HR",
    "MPI_ESM1_2_XR",
    "NICAM16_8S",
]

REQUEST_TIMEOUT = (10, 180)
MAX_REQUEST_ATTEMPTS = 3

def aggregate_daily_to_monthly(
    daily_values: np.ndarray,
    date_strings: List[str],
    aggregate_fn,
) -> np.ndarray:
    """Aggregate daily values to monthly scalars, returning a flat 12*n_years array.

    Values are ordered year-major: [Jan_y1, Feb_y1, ..., Dec_y1, Jan_y2, ...].

    Args:
        daily_values: 1-D array of daily values, aligned with date_strings.
            Missing values (``None`` in API responses) are ignored.
        date_strings: list of ISO date strings (e.g. "1995-01-15") from the API.
        aggregate_fn: applied to daily values within each (year, month), e.g.
            np.mean for temperature, np.sum for rain/ET.

    Returns:
        Flat array of length 12 * n_years.
    """
    year_month_vals: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    years = set()
    for date_str, val in zip(date_strings, daily_values):
        year, month = int(date_str[:4]), int(date_str[5:7])
        years.add(year)
        if val is not None:
            year_month_vals[(year, month)].append(float(val))

    result = []
    for year in sorted(years):
        for month in range(1, 13):
            vals = year_month_vals.get((year, month), [])
            result.append(float(aggregate_fn(vals)) if vals else np.nan)

    return np.array(result)


def get_climate_historical_data(
    longitude: float, latitude: float
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Get climate data for a given location from the Open-Meteo archive API.

    Returns a 3-tuple of (temperature, rain, evap), each a flat array of length
    12 * 30 = 360, in year-major month order: [Jan_y1, Feb_y1, ..., Dec_y30].

    Returns None if the API call fails.

    Note: PET-to-evaporation conversion (/ 0.75) is applied in climate.py
    from_location(), so evap values here are in PET units.
    """
    current_year = datetime.now().year
    last_full_year = current_year - 1
    start_year = last_full_year - 29

    start_date = datetime(start_year, 1, 1).strftime("%Y-%m-%d")
    end_date = datetime(last_full_year, 12, 31).strftime("%Y-%m-%d")

    api_response = get_weather_history(
        latitude=latitude,
        longitude=longitude,
        daily_params=[
            "temperature_2m_mean",
            "rain_sum",
            "et0_fao_evapotranspiration",
        ],
        start_date=start_date,
        end_date=end_date,
    )

    if api_response is None:
        return None

    daily_data = api_response["daily"]
    date_strings: List[str] = daily_data["time"]

    temp = aggregate_daily_to_monthly(
        np.array(daily_data["temperature_2m_mean"]), date_strings, np.mean
    )
    rain = aggregate_daily_to_monthly(
        np.array(daily_data["rain_sum"]), date_strings, np.sum
    )
    evap = aggregate_daily_to_monthly(
        np.array(daily_data["et0_fao_evapotranspiration"]), date_strings, np.sum
    )

    return temp, rain, evap

def get_climate_forecast_data(
    longitude: float, latitude: float
) -> Optional[Tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[str]]]:
    """
    Get climate data for a given location from the Open-Meteo climate change API.

    Returns temperature, rain, and evap arrays for each climate model. Each
    array contains the 12 monthly averages for 2015-2038, followed by complete
    forecast years from 2027 onward. The requested end year is 2050, but an
    incomplete trailing year is omitted.

    Returns None if the API call fails.

    Note: PET-to-evaporation conversion (/ 0.75) is applied in climate.py
    from_location(), so evap values here are in PET units.
    """

    start_date = datetime(2015, 1, 1).strftime("%Y-%m-%d")
    end_date = datetime(2050, 12, 31).strftime("%Y-%m-%d")

    api_response = get_weather_future(
        latitude=latitude,
        longitude=longitude,
        daily_params=[
            "temperature_2m_mean",
            "precipitation_sum",
            "et0_fao_evapotranspiration_sum",
        ],
        start_date=start_date,
        end_date=end_date,
    )
    # NB: this is different from historical API, which uses rain_sum.
    # Two of the seven climate forecast models do not include rain_sum.
    # All seven include precipitation_sum. Since SHAMBA is focused on tropical
    # lowland areas, it is unlikely that the addition of snow will affect results.

    if api_response is None:
        return None

    daily_data = api_response["daily"]
    date_strings: List[str] = daily_data["time"]

    model_results = []
    utilised_climate_models = []
    climatology_years = 2038 - 2015 + 1
    climatology_months = climatology_years * MONTHS_COUNT
    forecast_start_index = (2027 - 2015) * MONTHS_COUNT

    for model in CLIMATE_MODELS:
        temp_array = np.array(daily_data[f"temperature_2m_mean_{model}"])
        precip_array = np.array(daily_data[f"precipitation_sum_{model}"])
        evap_array = np.array(daily_data[f"et0_fao_evapotranspiration_sum_{model}"])

        monthly_temp = aggregate_daily_to_monthly(
            temp_array, date_strings, np.mean
        )
        monthly_rain = aggregate_daily_to_monthly(
            precip_array, date_strings, np.sum
        )
        monthly_evap = aggregate_daily_to_monthly(
            evap_array, date_strings, np.sum
        )

        monthly_values = np.stack((monthly_temp, monthly_rain, monthly_evap))
        climatology = monthly_values[:, :climatology_months]
        if not np.all(np.isfinite(climatology)):
            continue

        forecast = monthly_values[:, forecast_start_index:]
        forecast = forecast.reshape(3, -1, MONTHS_COUNT)
        complete_years = np.all(np.isfinite(forecast), axis=(0, 2))
        incomplete_years = np.flatnonzero(~complete_years)
        forecast_year_count = (
            int(incomplete_years[0]) if incomplete_years.size else forecast.shape[1]
        )
        if forecast_year_count == 0:
            continue

        monthly_average = climatology.reshape(
            3, climatology_years, MONTHS_COUNT
        ).mean(axis=1)
        model_results.append(
            tuple(
                np.concatenate(
                    (monthly_average[i], forecast[i, :forecast_year_count].ravel())
                )
                for i in range(3)
            )
        )
        utilised_climate_models.append(model)

    if not utilised_climate_models:
        return None

    # Models can have different trailing availability. Keep their arrays aligned
    # so model averaging and sampling always compare the same forecast years.
    common_length = min(len(result[0]) for result in model_results)
    models_temp = [result[0][:common_length] for result in model_results]
    models_rain = [result[1][:common_length] for result in model_results]
    models_evap = [result[2][:common_length] for result in model_results]
    return models_temp, models_rain, models_evap, utilised_climate_models


@return_none_on_exception(requests.RequestException, socket.gaierror)
def get_weather_history(
    latitude: float,
    longitude: float,
    daily_params: List[str],
    start_date: str,
    end_date: str,
) -> Optional[Dict[str, Any]]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(daily_params),
        "models": "era5",
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "GMT",
    }

    response = requests.get(ARCHIVE_API_URL, params=params)
    # response.raise_for_status()
    return response.json()

@return_none_on_exception(requests.RequestException, socket.gaierror)
def get_weather_future(
    latitude: float,
    longitude: float,
    daily_params: List[str],
    start_date: str,
    end_date: str,
) -> Optional[Dict[str, Any]]:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": ",".join(daily_params),
        "models": ",".join(CLIMATE_MODELS),
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "GMT",
    }

    for attempt in range(MAX_REQUEST_ATTEMPTS):
        try:
            response = requests.get(
                CLIMATE_API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT,
            )
            response.raise_for_status()
            return response.json()
        except (requests.ConnectionError, requests.Timeout):
            if attempt == MAX_REQUEST_ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)

    return None
