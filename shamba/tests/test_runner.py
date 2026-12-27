"""Tests for monte_carlo/runner.py.

Covers:
- run_monte_carlo returns a list of length n_samples
- When no distribution_dict, every handle_intervention call receives identical inputs
- summarise_mc_results: correct column names, array shapes, and numeric values
- write_mc_summary_csv: produces a readable CSV with correct headers and year column
"""

import csv
import os
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

from model.monte_carlo.runner import (
    run_monte_carlo,
    summarise_mc_results,
    write_all_mc_summary_csv,
    write_mc_metadata,
    write_mc_summary_csv,
)
from model.monte_carlo.distribution_handler import DistributionSpec
from model.soil_models.soil_model_types import SoilModelType
from model.climate import ClimateSamplingMode


class _InProcessExecutor:
    """Drop-in replacement for ProcessPoolExecutor that runs in the same process.

    Used in tests so that mock patches on handle_intervention are visible to
    the worker function, which would otherwise run in a separate spawned process
    and not inherit the patch.
    """
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def map(self, fn, iterable):
        return [fn(item) for item in iterable]


# ---------------------------------------------------------------------------
# Helpers — minimal fake objects matching the interfaces sampler.py expects
# ---------------------------------------------------------------------------

class FakeSoilParams:
    def __init__(self):
        self.Cy0 = 5.0
        self.clay = 30.0
        self.depth = 30.0
        self.Ceq = 10.0
        self.iom = 1.0
        self.Cy0_q05 = 5.0
        self.Cy0_q95 = 5.0
        self.clay_q05 = 30.0
        self.clay_q95 = 30.0


class FakeClimateData:
    def __init__(self):
        self.temperature = np.array([20.0] * 12)
        self.rain = np.array([80.0] * 12)
        self.evaporation = np.array([50.0] * 12)
        self.temperature_std = np.zeros(12)
        self.rain_std = np.zeros(12)
        self.evaporation_std = np.zeros(12)


class FakeClimateDataWithUncertainty:
    """Non-zero std, so sample_climate_params() actually draws distinct values
    per sample instead of returning the mean every time (see FakeClimateData)."""
    def __init__(self):
        self.temperature = np.array([20.0] * 12)
        self.rain = np.array([80.0] * 12)
        self.evaporation = np.array([50.0] * 12)
        self.temperature_std = np.full(12, 2.0)
        self.rain_std = np.full(12, 5.0)
        self.evaporation_std = np.full(12, 3.0)


BASE_INPUT = {
    "temp": np.array([20.0] * 12),
    "rain": np.array([80.0] * 12),
    "evap": np.array([50.0] * 12),
    "crop_proj_yd1": np.array([5.0, 6.0, 7.0]),
}

FIXED_RESULT = object()  # sentinel — any unique value


def fake_forward(_soil, _climate):
    return MagicMock()


def fake_inverse(_soil, _climate):
    return MagicMock()


# ---------------------------------------------------------------------------
# Tests
#
# Each test patches two names in the runner module:
#
#   handle_intervention — replaced with a MagicMock so tests never execute the
#       real model (which requires a fully-formed input dictionary).  The mock
#       lets us inspect call count and keyword arguments without caring about
#       return values.
#
#   concurrent.futures.ProcessPoolExecutor — replaced with _InProcessExecutor
#       (defined above).  patch() only modifies the current process's memory,
#       so a real ProcessPoolExecutor would spawn child processes that import
#       runner.py fresh and never see the handle_intervention mock.
#       _InProcessExecutor runs map() as a plain list comprehension in the same
#       process, keeping the mock visible to every sample call.
# ---------------------------------------------------------------------------

def test_run_monte_carlo_returns_n_samples():
    """Result list has exactly n_samples entries."""
    with patch("model.monte_carlo.runner.handle_intervention", return_value=FIXED_RESULT), \
         patch("model.monte_carlo.runner.concurrent.futures.ProcessPoolExecutor", _InProcessExecutor):
        results = run_monte_carlo(
            base_input_dict=BASE_INPUT,
            soil_params=FakeSoilParams(),
            climate=FakeClimateData(),
            n_samples=5,
            create_forward_soil_model=fake_forward,
            create_inverse_soil_model=fake_inverse,
            n_proj_cohorts=1,
            n_base_cohorts=1,
            tree_species_data={},
            crop_species_data={},
            pool_species_data={},
            seed=0,
        )
    assert len(results) == 5


def test_run_monte_carlo_deterministic_no_distributions():
    """With no distribution_dict, every call to handle_intervention receives
    identical intervention_input dicts."""
    captured_inputs = []

    def capture(**kwargs):
        captured_inputs.append(kwargs["intervention_input"])
        return FIXED_RESULT

    with patch("model.monte_carlo.runner.handle_intervention", side_effect=capture), \
         patch("model.monte_carlo.runner.concurrent.futures.ProcessPoolExecutor", _InProcessExecutor):
        run_monte_carlo(
            base_input_dict=BASE_INPUT,
            soil_params=FakeSoilParams(),
            climate=FakeClimateData(),
            n_samples=4,
            create_forward_soil_model=fake_forward,
            create_inverse_soil_model=fake_inverse,
            n_proj_cohorts=1,
            n_base_cohorts=1,
            tree_species_data={},
            crop_species_data={},
            pool_species_data={},
            seed=42,
        )

    assert len(captured_inputs) == 4
    first = captured_inputs[0]
    for subsequent in captured_inputs[1:]:
        assert set(first.keys()) == set(subsequent.keys())
        for key in first:
            np.testing.assert_array_equal(
                np.asarray(first[key]),
                np.asarray(subsequent[key]),
                err_msg=f"Input '{key}' differs between samples despite zero uncertainty",
            )


def test_run_monte_carlo_fixed_climate_ignores_nonzero_std():
    """Fixed mode retains climate SD metadata without sampling from it."""
    climate = FakeClimateDataWithUncertainty()
    captured_climate = []

    def capture(**kwargs):
        captured_climate.append(kwargs["climate"])
        return FIXED_RESULT

    with patch("model.monte_carlo.runner.handle_intervention", side_effect=capture), \
         patch("model.monte_carlo.runner.concurrent.futures.ProcessPoolExecutor", _InProcessExecutor):
        run_monte_carlo(
            base_input_dict=BASE_INPUT,
            soil_params=FakeSoilParams(),
            climate=climate,
            n_samples=3,
            create_forward_soil_model=fake_forward,
            create_inverse_soil_model=fake_inverse,
            n_proj_cohorts=1,
            n_base_cohorts=1,
            tree_species_data={},
            crop_species_data={},
            pool_species_data={},
            climate_sampling_mode=ClimateSamplingMode.FIXED,
            seed=7,
        )

    assert captured_climate == [climate, climate, climate]


def test_run_monte_carlo_forecast_mode_samples_complete_models():
    """Forecast mode selects complete model objects rather than parameter draws."""
    model_a = FakeClimateData()
    model_b = FakeClimateData()
    model_b.temperature.fill(30.0)
    models = {"a": model_a, "b": model_b}
    captured_climate = []

    def capture(**kwargs):
        captured_climate.append(kwargs["climate"])
        return FIXED_RESULT

    with patch("model.monte_carlo.runner.handle_intervention", side_effect=capture), \
         patch("model.monte_carlo.runner.concurrent.futures.ProcessPoolExecutor", _InProcessExecutor):
        run_monte_carlo(
            base_input_dict=BASE_INPUT,
            soil_params=FakeSoilParams(),
            climate=models,
            n_samples=5,
            create_forward_soil_model=fake_forward,
            create_inverse_soil_model=fake_inverse,
            n_proj_cohorts=1,
            n_base_cohorts=1,
            tree_species_data={},
            crop_species_data={},
            pool_species_data={},
            climate_sampling_mode=ClimateSamplingMode.FORECAST_MODEL,
            seed=7,
        )

    assert all(climate in models.values() for climate in captured_climate)


def test_run_monte_carlo_checkpointing_does_not_reuse_climate_across_batches():
    """Regression test: each checkpoint batch must draw its own slice of
    climate_samples."""
    captured_climate = []

    def capture(**kwargs):
        captured_climate.append(kwargs["climate"])
        return FIXED_RESULT

    with patch("model.monte_carlo.runner.handle_intervention", side_effect=capture), \
         patch("model.monte_carlo.runner.concurrent.futures.ProcessPoolExecutor", _InProcessExecutor):
        run_monte_carlo(
            base_input_dict=BASE_INPUT,
            soil_params=FakeSoilParams(),
            climate=FakeClimateDataWithUncertainty(),
            n_samples=4,
            create_forward_soil_model=fake_forward,
            create_inverse_soil_model=fake_inverse,
            n_proj_cohorts=1,
            n_base_cohorts=1,
            tree_species_data={},
            crop_species_data={},
            pool_species_data={},
            seed=7,
            checkpoint_every=2,
            climate_sampling_mode=ClimateSamplingMode.PARAMETRIC,
        )

    assert len(captured_climate) == 4
    # Batch 2 (samples 2, 3) must not repeat batch 1's (samples 0, 1) draws.
    assert not np.array_equal(captured_climate[2].temperature, captured_climate[0].temperature)
    assert not np.array_equal(captured_climate[3].temperature, captured_climate[1].temperature)



# ---------------------------------------------------------------------------
# Species-parameter sampling wiring (Part 1 Step 1d)
# ---------------------------------------------------------------------------

def test_run_monte_carlo_species_distribution_key_does_not_crash_and_perturbs_species():
    """A tree_*_sp{N} distribution key must route to sample_species_params(), not
    reach draw_samples() — which does a direct base_input_dict[key] lookup and
    would raise a KeyError, since species-lookup keys were never part of the
    flat intervention-input dict."""
    tree_species_data = {
        1: {
            "species": 1, "name": "sp1", "wood_dens": 0.6, "carbon": 0.5,
            "nitrogen": np.array([0.01, 0.01, 0.01, 0.01, 0.01]), "root_to_shoot": 0.26,
        },
    }
    captured_tree_species = []

    def capture(**kwargs):
        captured_tree_species.append(kwargs["tree_species_data"])
        return FIXED_RESULT

    spec = DistributionSpec(
        parameter="tree_wood_dens_sp1", distribution="uniform",
        spread_lower=0.2, spread_upper=0.2, min_abs=None,
        max_abs=None,
    )

    with patch("model.monte_carlo.runner.handle_intervention", side_effect=capture), \
         patch("model.monte_carlo.runner.concurrent.futures.ProcessPoolExecutor", _InProcessExecutor):
        run_monte_carlo(
            base_input_dict=BASE_INPUT,
            soil_params=FakeSoilParams(),
            climate=FakeClimateData(),
            n_samples=5,
            create_forward_soil_model=fake_forward,
            create_inverse_soil_model=fake_inverse,
            n_proj_cohorts=1,
            n_base_cohorts=1,
            tree_species_data=tree_species_data,
            crop_species_data={},
            pool_species_data={},
            distribution_dict={"tree_wood_dens_sp1": spec},
            seed=3,
        )

    wood_dens_values = {round(float(t[1]["wood_dens"]), 8) for t in captured_tree_species}
    assert len(wood_dens_values) > 1, "Expected spread across samples for the distributed species param"



# ---------------------------------------------------------------------------
# Helpers for summarise_mc_results / write_mc_summary_csv
# ---------------------------------------------------------------------------

def _make_fake_result(n_years, offset=0.0):
    """Return a minimal object satisfying all field accesses in the getter dicts."""
    zeros = np.zeros(n_years)
    ones = np.ones(n_years)
    r = MagicMock()
    # base
    r.soil_base_emissions = zeros
    r.tree_base_emissions = zeros
    r.fire_base_emissions = zeros
    r.litter_base_emissions = zeros
    r.fertiliser_base_emissions = zeros
    r.crop_base_emissions = zeros
    r.emit_base_emissions = zeros
    # project
    r.soil_project_emissions = ones + offset
    r.tree_project_emissions = ones + offset
    r.fire_project_emissions = ones + offset
    r.litter_project_emissions = ones + offset
    r.fertiliser_project_emissions = ones + offset
    r.crop_project_emissions = ones + offset
    r.emit_project_emissions = ones + offset
    # diff
    r.soil_difference = ones + offset
    r.tree_difference = ones + offset
    r.fire_difference = ones + offset
    r.litter_difference = ones + offset
    r.fertiliser_difference = ones + offset
    r.crop_difference = ones + offset
    # soil stocks
    soil_model = MagicMock()
    soil_model.SOC = np.full((n_years, 4), 1.0 + offset)
    soil_model.soil.iom = 1.0 + offset
    r.for_soil = soil_model
    r.base_forward_soil_data = soil_model
    r.project_forward_soil_data = soil_model
    # tree stocks and mass balance
    tree_project = MagicMock()
    tree_project.stand_biomass = np.full((n_years, 5), 1.0 + offset)
    tree_project.balance = {
        key: ones + offset for key in ("in_", "out", "acc", "bal")
    }
    r.tree_projects = [tree_project]
    return r


# ---------------------------------------------------------------------------
# summarise_mc_results — structure
# ---------------------------------------------------------------------------

def test_summarise_mc_results_column_names():
    """Expected columns are present in every scenario dict."""
    results = [_make_fake_result(5) for _ in range(3)]
    summaries = summarise_mc_results(results)
    pools = ["soil", "tree", "fire", "litter", "fertiliser", "crop", "emit"]
    stats = ["mean", "std", "q05", "q25", "q50", "q75", "q95"]
    for scenario in (summaries.base_yearly, summaries.project_yearly, summaries.diff_yearly):
        for pool in pools:
            for stat in stats:
                assert f"{pool}_{stat}" in scenario, f"Missing column {pool}_{stat}"


def test_summarise_mc_results_all_scenarios_same_keys():
    """base, project, and diff dicts have identical column sets."""
    results = [_make_fake_result(5) for _ in range(3)]
    summaries = summarise_mc_results(results)
    assert set(summaries.base_yearly.keys()) == set(summaries.project_yearly.keys()) == set(summaries.diff_yearly.keys())


def test_summarise_mc_results_array_length():
    """Each column array has length n_years in every scenario dict."""
    n_years = 7
    results = [_make_fake_result(n_years) for _ in range(4)]
    summaries = summarise_mc_results(results)
    for scenario in (summaries.base_yearly, summaries.project_yearly, summaries.diff_yearly):
        for col, arr in scenario.items():
            assert len(arr) == n_years, f"Column {col} has length {len(arr)}, expected {n_years}"


# ---------------------------------------------------------------------------
# summarise_mc_results — values
# ---------------------------------------------------------------------------

def test_summarise_mc_results_pads_shorter_initialisation_runs():
    """Initialisation stocks are start-padded and the padding is ignored."""
    results = [_make_fake_result(3), _make_fake_result(3, offset=2.0)]
    short_initialisation = MagicMock()
    short_initialisation.SOC = np.ones((2, 4))
    short_initialisation.soil.iom = 1.0
    results[0].for_soil = short_initialisation

    soil_stocks = summarise_mc_results(results).soil_stocks

    np.testing.assert_array_equal(
        soil_stocks["initialisation_DPM_mean"],
        np.array([3.0, 2.0, 2.0]),
    )


def test_summarise_mc_results_zero_std_when_identical():
    """When all samples are identical, std is zero in every scenario."""
    results = [_make_fake_result(4, offset=1.0) for _ in range(10)]
    summaries = summarise_mc_results(results)
    pools = ["soil", "tree", "fire", "litter", "fertiliser", "crop", "emit"]
    for scenario in (summaries.base_yearly, summaries.project_yearly, summaries.diff_yearly):
        for pool in pools:
            np.testing.assert_array_equal(
                scenario[f"{pool}_std"],
                np.zeros(4),
                err_msg=f"std should be 0 for {pool} when all samples are identical",
            )


def test_summarise_mc_results_known_mean():
    """Mean of emit diff equals the known per-year mean across samples."""
    n_years = 3
    offsets = [1.0, 2.0, 4.0]
    results = [_make_fake_result(n_years, offset=o) for o in offsets]
    summaries = summarise_mc_results(results)
    # emit_difference per sample = 1 + offset; mean = 1 + mean(offsets)
    expected_mean = 1.0 + np.mean(offsets)
    np.testing.assert_allclose(
        summaries.diff_yearly["emit_mean"],
        np.full(n_years, expected_mean),
        rtol=1e-10,
    )


def test_summarise_mc_results_q50_is_median():
    """q50 of diff matches the expected median for a known set of samples."""
    n_years = 2
    offsets = [0.0, 2.0, 10.0]
    results = [_make_fake_result(n_years, offset=o) for o in offsets]
    summaries = summarise_mc_results(results)
    # emit_difference per sample = 1 + offset; median = 1 + 2.0 = 3.0
    np.testing.assert_allclose(summaries.diff_yearly["emit_q50"], np.full(n_years, 3.0), rtol=1e-10)


def test_summarise_mc_results_base_is_zero():
    """Baseline emissions are zero in _make_fake_result; base summary mean should be zero."""
    results = [_make_fake_result(3) for _ in range(5)]
    summaries = summarise_mc_results(results)
    np.testing.assert_array_equal(summaries.base_yearly["emit_mean"], np.zeros(3))


# ---------------------------------------------------------------------------
# write_mc_summary_csv
# ---------------------------------------------------------------------------

def test_write_mc_summary_csv_headers(tmp_path):
    """CSV header row contains 'year' followed by all summary column names."""
    results = [_make_fake_result(3) for _ in range(2)]
    scenario = summarise_mc_results(results).diff_yearly
    out = str(tmp_path / "mc_diff.csv")
    write_mc_summary_csv(scenario, out)

    with open(out, newline="") as f:
        header = next(csv.reader(f))

    assert header[0] == "year"
    assert set(header[1:]) == set(scenario.keys())


def test_write_mc_summary_csv_row_count(tmp_path):
    """CSV has exactly n_years data rows (plus one header row)."""
    n_years = 5
    results = [_make_fake_result(n_years) for _ in range(2)]
    scenario = summarise_mc_results(results).diff_yearly
    out = str(tmp_path / "mc_diff.csv")
    write_mc_summary_csv(scenario, out)

    with open(out, newline="") as f:
        rows = list(csv.reader(f))

    assert len(rows) == n_years + 1  # header + data


def test_write_mc_summary_csv_year_column(tmp_path):
    """Year column contains 1, 2, ..., n_years."""
    n_years = 4
    results = [_make_fake_result(n_years) for _ in range(2)]
    scenario = summarise_mc_results(results).diff_yearly
    out = str(tmp_path / "mc_diff.csv")
    write_mc_summary_csv(scenario, out)

    with open(out, newline="") as f:
        years = [int(row["year"]) for row in csv.DictReader(f)]

    assert years == list(range(1, n_years + 1))


def test_write_mc_summary_csv_values_roundtrip(tmp_path):
    """CSV values match the summary within the five-significant-figure precision."""
    n_years = 3
    results = [_make_fake_result(n_years, offset=float(i)) for i in range(5)]
    scenario = summarise_mc_results(results).diff_yearly
    out = str(tmp_path / "mc_diff.csv")
    write_mc_summary_csv(scenario, out)

    with open(out, newline="") as f:
        rows = list(csv.DictReader(f))

    col = "emit_mean"
    for year_idx, row in enumerate(rows):
        assert float(row[col]) == pytest.approx(float(scenario[col][year_idx]), rel=1e-4)


def test_write_mc_summary_csv_limits_yearly_values_to_five_significant_figures(tmp_path):
    """Yearly values are written with at most five significant figures."""
    scenario = {
        "large": np.array([123.456789]),
        "small": np.array([0.000123456789]),
        "negative_zero": np.array([-0.0]),
    }
    out = str(tmp_path / "mc_yearly.csv")

    write_mc_summary_csv(scenario, out)

    with open(out, newline="") as f:
        row = next(csv.DictReader(f))

    assert row == {
        "year": "1",
        "large": "123.46",
        "small": "0.00012346",
        "negative_zero": "0",
    }


def test_write_mc_summary_csv_limits_scalar_values_to_five_significant_figures(tmp_path):
    """Scalar total values use the same significant-figure formatting."""
    scenario = {
        "large": np.float64(123.456789),
        "small": np.float64(0.000123456789),
    }
    out = str(tmp_path / "mc_total.csv")

    write_mc_summary_csv(scenario, out)

    with open(out, newline="") as f:
        row = next(csv.DictReader(f))

    assert row == {"large": "123.46", "small": "0.00012346"}


def test_write_mc_metadata_reports_roundoff_climate_std_as_zero(tmp_path):
    """Numerical noise in climate stds is not reported as uncertainty."""
    climate = FakeClimateData()
    climate.temperature_std.fill(2.751e-14)
    climate.rain_std.fill(2.751e-14)
    climate.evaporation_std.fill(2.751e-14)
    output_path = tmp_path / "mc_run_metadata.txt"

    write_mc_metadata(
        output_path=str(output_path),
        project_name="test",
        n_samples=10,
        seed=1,
        soil_model_type=SoilModelType.ROTH_C,
        repo_state="test",
        soil_params=FakeSoilParams(),
        distribution_dict=False,
        climate=climate,
        climate_data_type="test",
        climate_sampling_mode=ClimateSamplingMode.FIXED,
        sample_emission_factors=False,
        stability_status="Stability checks not run.",
    )

    metadata = output_path.read_text(encoding="utf-8")
    for label in ("Temp", "Rain", "evap"):
        assert (
            f"Climate {label} : mean monthly std=0 "
            "(no uncertainty — fixed value)"
        ) in metadata
