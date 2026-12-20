"""Tests for soil model validation functions."""

from unittest.mock import Mock

import numpy as np
import pytest
from model.common.data_sources.soil import SoilObservations
from model.model_validation import compare_model_measured_delta_soc


N_YEARS = 50


mock_obs_data = SoilObservations(
    year=np.array([0, 5, 10]),
    soc=np.array([5.0, 7.34, 8.0]),
    q05=np.array([3.33, 6.0, 6.5]),
    q95=np.array([7.0, 9.0, 9.4]),
)
# obs_deltas = [7.34 - 5.0 = 2.34, 8.0 - 7.34 = 0.66]

# The validation code only needs SOC: one row per project year and one column
# per modelled carbon pool. Its pool totals are 5, 7, and 8 at observation
# years 0, 5, and 10, respectively.
mock_forward_soil_data1 = Mock()
mock_forward_soil_data1.SOC = np.zeros((N_YEARS + 1, 4))
mock_forward_soil_data1.SOC[:, 0] = np.interp(
    np.arange(N_YEARS + 1),
    [0, 5, 10, N_YEARS],
    [5.0, 7.0, 8.0, 8.0],
)
# pred_deltas = [7.0 - 5.0 = 2, 8.0 - 7.0 = 1]
# bias = [-0.34, 0.34]
# bias_proportion = [-0.34 / 2.34 = -0.145, 0.34 / 0.66 = 0.515]

mock_forward_soil_data2 = Mock()
mock_forward_soil_data2.SOC = np.zeros((N_YEARS + 1, 4))
mock_forward_soil_data2.SOC[:, 0] = np.interp(
    np.arange(N_YEARS + 1),
    [0, 5, 10, N_YEARS],
    [5.0, 7.6, 7.9, 8.9],
)
# pred_deltas = [7.6 - 5.0 = 2.6, 7.9 - 7.6 = 0.3]
# bias = [0.26, -0.36]

# mean pred_deltas = [2.3, 0.65]
# mean bias = [-0.04, -0.01]
# mean bias_proprtion = [-0.04 / 2.34 = -0.017094, -0.01 / 0.66 = -0.015151]


def test_compare_one_model_measured_delta_soc():
    result = compare_model_measured_delta_soc(
        forward_soil_models=[mock_forward_soil_data1],
        obs_data=mock_obs_data,
        n_years=N_YEARS,
    )

    np.testing.assert_allclose(result["pred_deltas"], [2.0, 1.0])
    np.testing.assert_allclose(result["obs_deltas"], [2.34, 0.66])
    np.testing.assert_allclose(result["bias"], [-0.34, 0.34])
    np.testing.assert_allclose(result["bias_proportion"], [-0.34 / 2.34, 0.34 / 0.66])

def test_compare_multiple_model_measured_delta_soc():
    result = compare_model_measured_delta_soc(
        forward_soil_models=[mock_forward_soil_data1, mock_forward_soil_data2],
        obs_data=mock_obs_data,
        n_years=N_YEARS,
    )

    np.testing.assert_allclose(result["pred_deltas"], [2.3, 0.65])
    np.testing.assert_allclose(result["obs_deltas"], [2.34, 0.66])
    np.testing.assert_allclose(result["bias"], [-0.04, -0.01])
    np.testing.assert_allclose(result["bias_proportion"], [-0.04 / 2.34, -0.01 / 0.66])
    np.testing.assert_allclose(
        result["overlap"],
        [0.3639210311456844, 0.4500182944046016],
        # TODO: write out this calculation
    )


def test_duplicate_years_errors():
    mock_obs_duplicate_year = mock_obs_data._replace(year=np.array([0, 5, 5]))
    with pytest.raises(ValueError, match="same year"):
        compare_model_measured_delta_soc(
            forward_soil_models=[mock_forward_soil_data1, mock_forward_soil_data2],
            obs_data=mock_obs_duplicate_year,
            n_years=N_YEARS,
        )

def test_incomplete_quantiles_warns():
    mock_obs_quantile_warn = mock_obs_data._replace(q05=np.array([3.33]))
    with pytest.warns(UserWarning, match="ignored"):
        compare_model_measured_delta_soc(
            forward_soil_models=[mock_forward_soil_data1, mock_forward_soil_data2],
            obs_data=mock_obs_quantile_warn,
            n_years=N_YEARS,
        )
