"""Provides tests for module interpolate_time."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from openairclim.core import interpolate_time as inttm
from openairclim.utils.create_test_data import create_test_inv


@pytest.fixture(name="setup_valid_arguments", scope="module")
def fixture_setup_valid_arguments() -> tuple[dict, np.ndarray, dict]:
    """Setup valid arguments for interp_linear(config, years, val_dict).

    Returns dict, numpy.ndarray, dict: configuration dictionary, numpy array
        of years, dictionary of time series numpy arrays with species names
        as keys
    """
    config = {"time": {"range": [2000, 2011, 1]}}
    years = np.array([2000, 2010])
    val_dict = {"fuel": np.array([100, 150])}
    return config, years, val_dict


@pytest.fixture(name="setup_invalid_arguments", scope="module")
def fixture_setup_invalid_arguments() -> tuple[dict, np.ndarray, dict]:
    """Setup invalid arguments for interp_linear(config, years, val_dict).

    Returns dict, numpy.ndarray, dict: configuration dictionary, numpy array
        of years, dictionary of time series numpy arrays with species names
        as keys
    """
    config = {"time": {"range": [2000, 2011, 1]}}
    years = np.array([])
    val_dict = {"fuel": np.array([100, 150])}
    return config, years, val_dict


@pytest.fixture(name="inv_dict", scope="module")
def fixture_inv_dict() -> dict:
    """Fixture to create an example inv_dict."""
    return {2020: create_test_inv(year=2020), 2050: create_test_inv(year=2050)}


@pytest.mark.usefixtures("setup_valid_arguments", "setup_invalid_arguments")
class TestInterpLinear:
    """Tests function interp_linear(config, years, val_dict)."""

    def test_correct_input(self, setup_valid_arguments):
        """Valid input returns time_range and interp_dict (both numpy.ndarray)."""
        config, years, val_dict = setup_valid_arguments
        time_range, interp_dict = inttm.interp_linear(config, years, val_dict)
        # Test for correct output types
        assert isinstance(time_range, np.ndarray)
        assert isinstance(interp_dict, dict)
        # Test for non-empty array of interpolated values
        assert interp_dict["fuel"].size

    def test_incorrect_input(self, setup_invalid_arguments):
        """Invalid input returns IndexError."""
        config, years, val_dict = setup_invalid_arguments
        with pytest.raises(IndexError):
            inttm.interp_linear(config, years, val_dict)


@pytest.mark.usefixtures("setup_valid_arguments", "setup_invalid_arguments")
class TestInterpolate:
    """Tests function interpolate(config, years, val_dict)."""

    def test_correct_input(self, setup_valid_arguments):
        """Valid input returns time_range and interp_dict (both numpy.ndarray)."""
        config, years, vald_dict = setup_valid_arguments
        time_range, interp_dict = inttm.interpolate(config, years, vald_dict)
        # Test for correct output types
        assert isinstance(time_range, np.ndarray)
        assert isinstance(interp_dict, dict)
        # Test for non-empty array of interpolated values
        assert interp_dict["fuel"].size

    def test_incorrect_input(self, setup_invalid_arguments):
        """Invalid input returns IndexError."""
        config, years, val_dict = setup_invalid_arguments
        with pytest.raises(IndexError):
            inttm.interpolate(config, years, val_dict)


def _write_evolution_file(tmp_path: Path, fuel_units: str) -> dict:
    """Write a minimal time evolution netCDF file to tmp_path.

    Includes a 'fuel' variable in the given units, and returns a config
    dict pointing at it.

    Args:
        tmp_path (Path): Directory to write the file into (pytest's
            tmp_path fixture).
        fuel_units (str): Units string for the 'fuel' variable's "units"
            attribute.

    Returns:
        dict: Config dict with a "time" section pointing at the file.
    """
    evolution = xr.Dataset(
        {"fuel": ("time", [1.0, 2.0, 3.0], {"units": fuel_units})},
        coords={"time": [2000, 2010, 2020]},
    )
    evo_file = tmp_path / "evolution.nc"
    evolution.to_netcdf(evo_file)
    return {
        "time": {
            "dir": str(tmp_path),
            "file": "evolution.nc",
            "range": [2000, 2021, 1],
        }
    }


class TestInterpEvolution:
    """Tests function interp_evolution(config).

    Reads a real evolution netCDF file end-to-end.
    """

    def test_fuel_annual_rate_units_converted(self, tmp_path):
        """A 'fuel' variable declared as a mass accumulated per year.

        E.g. "Tg yr-1", is read and converted to kg correctly, rather than
        raising as dimensionally incompatible with plain mass.
        """
        config = _write_evolution_file(tmp_path, "Tg yr-1")
        _time_range, evo_interp_dict = inttm.interp_evolution(config)
        assert evo_interp_dict["fuel"][10] == pytest.approx(2.0e9)

    def test_fuel_plain_mass_units_converted(self, tmp_path):
        """A 'fuel' variable declared as a plain mass (e.g. "Tg", no rate).

        Is still converted directly, unaffected by the annual-rate handling.
        """
        config = _write_evolution_file(tmp_path, "Tg")
        _time_range, evo_interp_dict = inttm.interp_evolution(config)
        assert evo_interp_dict["fuel"][10] == pytest.approx(2.0e9)


class TestFilterToInvYears:
    """Tests function filter_to_inv_years(inv_years, time_range, interp_dict)."""

    def test_correct_input(self):
        """Valid input returns dictionary of arrays, filtered to inventory years."""
        inv_years = np.array([2010])
        time_range = np.arange(2000, 2021, 1, dtype=int)
        interp_dict = {"fuel": np.arange(0.0, 21.0, 1.0)}
        filtered_dict = inttm.filter_to_inv_years(inv_years, time_range, interp_dict)
        # Test for correct output type
        assert isinstance(filtered_dict, dict)
        # Test for correct output value
        assert filtered_dict["fuel"] == np.array([10.0])


class TestCalcNorm:
    """Tests function calc_norm(evo_dict, ei_inv_dict)."""

    def test_correct_input(self):
        """Valid input returns dictionary."""
        evo_dict = {"fuel": np.array([100.0]), "EI_CO2": np.array([1.0])}
        ei_inv_dict = {"fuel": np.array([200.0]), "EI_CO2": np.array([2.0])}
        norm_dict = inttm.calc_norm(evo_dict, ei_inv_dict)
        assert isinstance(norm_dict, dict)

    def test_correct_normalization(self):
        """Test for correct normalization."""
        evo_dict = {"fuel": np.array([100.0]), "EI_CO2": np.array([1.0])}
        ei_inv_dict = {"fuel": np.array([200.0]), "EI_CO2": np.array([2.0])}
        norm_dict = inttm.calc_norm(evo_dict, ei_inv_dict)
        expected_norm_dict = {"fuel": np.array(0.5), "CO2": np.array(0.25)}
        np.testing.assert_equal(norm_dict["fuel"], expected_norm_dict["fuel"])
        np.testing.assert_equal(norm_dict["CO2"], expected_norm_dict["CO2"])

    def test_incorrect_input(self):
        """Invalid ei_inv_dict (no fuel key, empty dict) returns KeyError."""
        evo_dict = {"fuel": np.array([100.0]), "EI_CO2": np.array([1.0])}
        ei_inv_dict = {}
        with pytest.raises(KeyError):
            inttm.calc_norm(evo_dict, ei_inv_dict)


@pytest.mark.usefixtures("inv_dict")
class TestCalcInvQuantities:
    """Tests function calc_inv_quantities(config, inv_dict)."""

    def test_correct_input(self, inv_dict):
        """Valid input returns np.ndarray, dict, dict."""
        # Input
        config = {"species": {"inv": ["CO2", "H2O"]}}
        # Output
        inv_years, inv_sum_dict, ei_inv_dict = inttm.calc_inv_quantities(
            config, inv_dict
        )
        assert isinstance(inv_years, np.ndarray)
        assert isinstance(inv_sum_dict, dict)
        assert isinstance(ei_inv_dict, dict)

    def test_correct_years(self, inv_dict):
        """Test for correct output years."""
        # Input
        inp_years = np.array(list(inv_dict.keys()))
        config = {"species": {"inv": ["CO2", "H2O"]}}
        # Output
        inv_years, _inv_sum_dict, _ei_inv_dict = inttm.calc_inv_quantities(
            config, inv_dict
        )
        np.testing.assert_equal(inv_years, inp_years)

    def test_correct_sums(self, inv_dict):
        """Test for correct sums."""
        # Input
        config = {"species": {"inv": ["CO2", "H2O"]}}
        # Expected sums
        expected_2020_fuel = inv_dict[2020].fuel.sum().values.item()
        expected_2020_co2 = inv_dict[2020].CO2.sum().values.item()
        expected_2050_fuel = inv_dict[2050].fuel.sum().values.item()
        expected_2050_co2 = inv_dict[2050].CO2.sum().values.item()
        # Output
        _inv_years, inv_sum_dict, _ei_inv_dict = inttm.calc_inv_quantities(
            config, inv_dict
        )
        # Test if arrays of computed fuels sums are as expected
        np.testing.assert_equal(
            inv_sum_dict["fuel"],
            np.array([expected_2020_fuel, expected_2050_fuel]),
        )
        # Test if arrays of computed CO2 sums are as expected
        np.testing.assert_equal(
            inv_sum_dict["CO2"],
            np.array([expected_2020_co2, expected_2050_co2]),
        )


@pytest.mark.usefixtures("inv_dict")
class TestNormInv:
    """Tests function norm_inv(inv_dict, norm_dict)."""

    def test_correct_input(self, inv_dict):
        """Valid input returns dictionary of xr.Dataset, keys are inventory years."""
        norm_dict = {"fuel": np.array([1.0, 2.0])}
        years = list(inv_dict.keys())
        out_dict = inttm.norm_inv(inv_dict, norm_dict)
        # Test for correct output type
        assert isinstance(out_dict, dict)
        # Test for correct dictionary keys (inventory years)
        assert list(out_dict.keys()) == years

    def test_correct_normalization(self, inv_dict):
        """Test for correct normalization of inventories."""
        # Input
        norm_dict = {"fuel": np.array([1.0, 2.0])}
        inp_2020_fuel_arr = inv_dict[2020].fuel.values
        inp_2050_fuel_arr = inv_dict[2050].fuel.values
        inp_2050_lon_arr = inv_dict[2050].lon.values
        inp_2050_lat_arr = inv_dict[2050].lat.values
        inp_2050_plev_arr = inv_dict[2050].plev.values
        # Output
        out_dict = inttm.norm_inv(inv_dict, norm_dict)
        out_2020_fuel_arr = out_dict[2020].fuel.values
        out_2050_fuel_arr = out_dict[2050].fuel.values
        out_2050_lon_arr = out_dict[2050].lon.values
        out_2050_lat_arr = out_dict[2050].lat.values
        out_2050_plev_arr = out_dict[2050].plev.values
        # Test for correct scaling of fuel data variable
        np.testing.assert_equal(out_2020_fuel_arr, inp_2020_fuel_arr)
        np.testing.assert_equal(out_2050_fuel_arr, (2.0 * inp_2050_fuel_arr))
        # Test that coordinates remain unchanged
        np.testing.assert_equal(out_2050_lon_arr, inp_2050_lon_arr)
        np.testing.assert_equal(out_2050_lat_arr, inp_2050_lat_arr)
        np.testing.assert_equal(out_2050_plev_arr, inp_2050_plev_arr)

    def test_incorrect_input(self, inv_dict):
        """Invalid norm_dict (no fuel key, empty dict) returns KeyError."""
        norm_dict = {}
        with pytest.raises(KeyError):
            inttm.norm_inv(inv_dict, norm_dict)


@pytest.mark.usefixtures("inv_dict")
class TestScaleInv:
    """Tests function scale_inv(inv_dict, scale_dict)."""

    def test_correct_input(self, inv_dict):
        """Valid input returns dictionary of xr.Dataset, keys are inventory years."""
        scale_dict = {"scaling": np.array([1.0, 2.0])}
        years = list(inv_dict.keys())
        out_dict = inttm.scale_inv(inv_dict, scale_dict)
        # Test for correct output type
        assert isinstance(out_dict, dict)
        # Test for correct dictionary keys (inventory years)
        assert list(out_dict.keys()) == years

    def test_correct_scaling(self, inv_dict):
        """Test for correct scaling of inventories."""
        # Input
        scale_dict = {"scaling": np.array([1.0, 2.0])}
        inp_2020_fuel_arr = inv_dict[2020].fuel.values
        inp_2050_fuel_arr = inv_dict[2050].fuel.values
        inp_2050_lon_arr = inv_dict[2050].lon.values
        inp_2050_lat_arr = inv_dict[2050].lat.values
        inp_2050_plev_arr = inv_dict[2050].plev.values
        # Output
        out_dict = inttm.scale_inv(inv_dict, scale_dict)
        out_2020_fuel_arr = out_dict[2020].fuel.values
        out_2050_fuel_arr = out_dict[2050].fuel.values
        out_2050_lon_arr = out_dict[2050].lon.values
        out_2050_lat_arr = out_dict[2050].lat.values
        out_2050_plev_arr = out_dict[2050].plev.values
        # Test for correct scaling of fuel data variable
        np.testing.assert_equal(out_2020_fuel_arr, inp_2020_fuel_arr)
        np.testing.assert_equal(out_2050_fuel_arr, (2.0 * inp_2050_fuel_arr))
        # Test that coordinates remain unchanged
        np.testing.assert_equal(out_2050_lon_arr, inp_2050_lon_arr)
        np.testing.assert_equal(out_2050_lat_arr, inp_2050_lat_arr)
        np.testing.assert_equal(out_2050_plev_arr, inp_2050_plev_arr)

    def test_incorrect_input(self, inv_dict):
        """Invalid scale_dict (invalid key) returns KeyError."""
        scale_dict = {"invalid_key": np.array([1.0, 2.0])}
        with pytest.raises(KeyError):
            inttm.scale_inv(inv_dict, scale_dict)


class TestApplyNorm:
    """Tests function apply_norm(config, val_dict, inv_dict)."""

    @staticmethod
    def _make_inv(year: int, fuel_val: float, co2_val: float) -> xr.Dataset:
        """Create a minimal deterministic inventory Dataset.

        Args:
            year (int): Inventory year attribute.
            fuel_val (float): Total fuel [kg].
            co2_val (float): Total CO2 emissions [kg].

        Returns:
            xarray.Dataset: Single-point inventory dataset.
        """
        return xr.Dataset(
            {
                "lon": ("index", [10.0]),
                "lat": ("index", [50.0]),
                "plev": ("index", [250.0]),
                "fuel": ("index", [fuel_val], {"units": "kg"}),
                "CO2": ("index", [co2_val], {"units": "kg"}),
            },
            coords={"index": [0]},
            attrs={"Inventory_Year": year},
        )

    @staticmethod
    def _write_norm_config(tmp_path: Path, time_range: list[int]) -> dict:
        """Write a normalization evolution file and build its config dict.

        Args:
            tmp_path (Path): Temporary directory for the evolution netCDF file.
            time_range (list[int]): Simulation ``[start, end, step]`` range.

        Returns:
            dict: Configuration dictionary pointing to the evolution file.
        """
        evo = xr.Dataset(
            {"fuel": ("time", [50.0, 100.0, 200.0], {"units": "kg"})},
            coords={"time": [1990, 2020, 2060]},
            attrs={"Type": "norm"},
        )
        evo.to_netcdf(tmp_path / "evo_norm.nc")
        return {
            "species": {"inv": ["CO2"]},
            "time": {
                "dir": str(tmp_path),
                "file": "evo_norm.nc",
                "range": time_range,
            },
        }

    @pytest.mark.parametrize(
        "time_range",
        [
            [1990, 2051, 1],
            [2020, 2061, 1],
            [1990, 2061, 1],
        ],
    )
    def test_multiple_inventories_outside_bounds_raises(
        self, tmp_path: Path, time_range: list[int]
    ):
        """Multi-inventory normalization raises instead of extrapolating to zero.

        With fuel=10 in 2020 and fuel=20 in 2050, linear extrapolation to 1990
        would hit 0.0 and trigger a divide-by-zero error in calc_norm.
        """
        config = self._write_norm_config(tmp_path, time_range)
        inv_dict = {
            2020: self._make_inv(2020, fuel_val=10.0, co2_val=30.0),
            2050: self._make_inv(2050, fuel_val=20.0, co2_val=60.0),
        }
        val_dict = {"CO2": np.array([30.0, 60.0])}
        with pytest.raises(
            IndexError, match="time_range first and last year must be inventory years"
        ):
            inttm.apply_norm(config, val_dict, inv_dict)
        with pytest.raises(
            IndexError, match="time_range first and last year must be inventory years"
        ):
            inttm.apply_evolution(config, val_dict, inv_dict)

    def test_multiple_inventories_within_bounds(self, tmp_path: Path):
        """Multi-inventory normalization succeeds when endpoints are inv_years."""
        config = self._write_norm_config(tmp_path, [2020, 2051, 1])
        inv_dict = {
            2020: self._make_inv(2020, fuel_val=10.0, co2_val=30.0),
            2050: self._make_inv(2050, fuel_val=20.0, co2_val=60.0),
        }
        val_dict = {"CO2": np.array([30.0, 60.0])}
        time_range, out_dict = inttm.apply_norm(config, val_dict, inv_dict)
        # Constant EI_CO2 = 3.0 -> normalized CO2 = 3.0 * evo_fuel
        expected_evo_fuel = np.interp(
            time_range, [1990, 2020, 2060], [50.0, 100.0, 200.0]
        )
        assert np.all(np.isfinite(out_dict["CO2"]))
        np.testing.assert_allclose(out_dict["CO2"], 3.0 * expected_evo_fuel)

    def test_single_inventory_extends_beyond_inv_year(self, tmp_path: Path):
        """Single-inventory normalization still works beyond the inventory year."""
        config = self._write_norm_config(tmp_path, [1990, 2061, 1])
        inv_dict = {2020: self._make_inv(2020, fuel_val=10.0, co2_val=30.0)}
        val_dict = {"CO2": np.array([30.0])}
        time_range, out_dict = inttm.apply_norm(config, val_dict, inv_dict)
        expected_evo_fuel = np.interp(
            time_range, [1990, 2020, 2060], [50.0, 100.0, 200.0]
        )
        assert np.all(np.isfinite(out_dict["CO2"]))
        np.testing.assert_allclose(out_dict["CO2"], 3.0 * expected_evo_fuel)
