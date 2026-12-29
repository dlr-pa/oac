"""Provides tests for module read_netcdf."""

import logging
import os
from pathlib import Path

import pytest
import xarray as xr

from openairclim.core import read_netcdf
from openairclim.utils.create_test_data import create_test_inv

# from unittest.mock import patch

abspath = os.path.abspath(__file__)
dname = os.path.dirname(abspath)
os.chdir(dname)

# CONSTANTS
REPO_PATH = "repository/"
INV_NAME = "test_inv.nc"
BG_NAME = "co2_bg.nc"


@pytest.fixture(name="open_nc", scope="class")
def fixture_open_nc() -> dict:
    """Open netCDF file for multiple tests.

    Returns:
        dict: Dictionary of xarrays
    """
    xr_dict = read_netcdf.open_netcdf(REPO_PATH + BG_NAME)
    return xr_dict


@pytest.mark.usefixtures("open_nc")
class TestOpenNetcdf:
    """Tests function open_netcdf(netcdf)."""

    def test_type(self, open_nc):
        """Open netcdf file and test if output is of type dictionary."""
        xr_dict = open_nc
        assert isinstance(xr_dict, dict)

    def test_key(self, open_nc):
        """Open netcdf file and test if keys of dictionary are input file basenames."""
        xr_dict = open_nc
        assert "co2_bg" in xr_dict

    def test_xarray(self, open_nc):
        """Open netcdf file and test if dictionary values are of type xarray.Dataset."""
        xr_dict = open_nc
        val = xr_dict["co2_bg"]
        assert isinstance(val, xr.Dataset)


@pytest.fixture(name="setup_arguments", scope="class")
def fixture_setup_arguments() -> tuple[dict, dict]:
    """Setup config and inv_dict arguments for check_spec_attributes.

    Returns:
        dict: Configuration dictionary from config
        dict: Dictionary of inventory xarrays, keys are years of input inventories
    """
    config = {"species": {"inv": ["CO2"], "nox": "NO", "out": ["CO2"]}}
    file_path = REPO_PATH + INV_NAME
    inv = xr.load_dataset(file_path)
    key = inv.attrs["Inventory_Year"]
    inv_dict = {key: inv}
    return config, inv_dict


@pytest.mark.usefixtures("setup_arguments")
class TestCheckSpecAttributes:
    """Tests function check_spec_attributes(config, inv_dict)."""

    def test_correct_input(self, setup_arguments):
        """Correct input returns no Error."""
        config, inv_dict = setup_arguments
        read_netcdf.check_spec_attributes(config, inv_dict)

    def test_no_attributes(self, setup_arguments):
        """Missing attributes in inventory for species raises KeyError."""
        config, inv_dict = setup_arguments
        inv_dict[2020]["CO2"].attrs = {}
        with pytest.raises(KeyError):
            read_netcdf.check_spec_attributes(config, inv_dict)

    def test_no_units(self, setup_arguments):
        """Missing units in inventory for species raises KeyError."""
        config, inv_dict = setup_arguments
        inv_dict[2020]["CO2"].attrs = {"long_name": "CO2"}
        with pytest.raises(KeyError):
            read_netcdf.check_spec_attributes(config, inv_dict)

    def test_incorrect_units(self, setup_arguments):
        """Incorrect units in inventory for species raises KeyError."""
        config, inv_dict = setup_arguments
        inv_dict[2020]["CO2"].attrs["units"] = "incorrect-unit"
        with pytest.raises(KeyError):
            read_netcdf.check_spec_attributes(config, inv_dict)

    def test_alternate_mass_unit_accepted(self, setup_arguments):
        """A dimensionally correct but non-'kg' mass unit is now accepted."""
        config, inv_dict = setup_arguments
        inv_dict[2020]["CO2"].attrs["units"] = "g"
        read_netcdf.check_spec_attributes(config, inv_dict)

    def test_wrong_dimension_for_species_raises(self, setup_arguments):
        """A length unit given for a mass species (CO2) raises KeyError."""
        config, inv_dict = setup_arguments
        inv_dict[2020]["CO2"].attrs["units"] = "km"
        with pytest.raises(KeyError):
            read_netcdf.check_spec_attributes(config, inv_dict)


class TestCheckEvolutionAttributes:
    """Tests function check_evolution_attributes(evolution)."""

    def test_no_fuel_variable_is_ignored(self):
        """An evolution file without a 'fuel' variable is not checked."""
        evolution = xr.Dataset({"EI_CO2": ("time", [1.0, 2.0])})
        read_netcdf.check_evolution_attributes(evolution)

    def test_correct_units(self):
        """Correct 'fuel' units returns no error."""
        evolution = xr.Dataset({"fuel": ("time", [1.0, 2.0], {"units": "Tg"})})
        read_netcdf.check_evolution_attributes(evolution)

    def test_annual_rate_units_accepted(self):
        """'fuel' declared as a mass accumulated per year is accepted.

        E.g. "Tg yr-1", not just a plain mass.
        """
        evolution = xr.Dataset({"fuel": ("time", [1.0, 2.0], {"units": "Tg yr-1"})})
        read_netcdf.check_evolution_attributes(evolution)

    def test_no_units_raises(self):
        """Missing 'fuel' units raises KeyError."""
        evolution = xr.Dataset({"fuel": ("time", [1.0, 2.0])})
        with pytest.raises(KeyError):
            read_netcdf.check_evolution_attributes(evolution)

    def test_incorrect_units_raises(self):
        """Unparseable 'fuel' units raises KeyError."""
        evolution = xr.Dataset(
            {"fuel": ("time", [1.0, 2.0], {"units": "incorrect-unit"})}
        )
        with pytest.raises(KeyError):
            read_netcdf.check_evolution_attributes(evolution)

    def test_wrong_dimension_raises(self):
        """A length unit given for 'fuel' raises KeyError."""
        evolution = xr.Dataset({"fuel": ("time", [1.0, 2.0], {"units": "km"})})
        with pytest.raises(KeyError):
            read_netcdf.check_evolution_attributes(evolution)


class TestSplitInventoryByAircraft:
    """Tests function split_inventory_by_aircraft(config, inv_dict)."""

    @pytest.fixture(scope="class")
    @classmethod
    def inv_dict(cls) -> dict:
        """Fixture to create an example inv_dict."""
        ac_lst = ["LR", "REG"]
        return {
            2020: create_test_inv(year=2020, size=100, ac_lst=ac_lst),
            2030: create_test_inv(year=2030, size=100, ac_lst=ac_lst),
            2040: create_test_inv(year=2040, size=100, ac_lst=ac_lst),
            2050: create_test_inv(year=2050, size=100, ac_lst=ac_lst),
        }

    @pytest.fixture(scope="class")
    @classmethod
    def inv_dict_no_ac(cls) -> dict:
        """Fixture to create an example inv_dict without ac coordinate."""
        return {
            2020: create_test_inv(year=2020, size=100),
            2030: create_test_inv(year=2030, size=100),
            2040: create_test_inv(year=2040, size=100),
            2050: create_test_inv(year=2050, size=100),
        }

    def test_valid_aircraft(self, inv_dict):
        """Tests function with valid aircraft identifiers."""
        config = {"species": {"out": ["CO2"]}, "aircraft": {"types": ["LR", "REG"]}}
        result = read_netcdf.split_inventory_by_aircraft(config, inv_dict)
        assert "LR" in result
        assert "REG" in result
        assert 2020 in result["LR"]  # noqa: PLR2004
        assert isinstance(result["LR"][2020], xr.Dataset)
        assert "ac" in result["LR"][2020].data_vars
        assert set(result["LR"][2020].ac.data) == {"LR"}

    def test_missing_aircraft(self, inv_dict_no_ac):
        """Tests function when inv_dict does not have ac data variable."""
        # do not include cont as output
        config = {"species": {"out": []}, "aircraft": {"types": ["LR", "REG"]}}
        result = read_netcdf.split_inventory_by_aircraft(config, inv_dict_no_ac)
        assert "TOTAL" in result
        assert 2020 in result["TOTAL"]  # noqa: PLR2004
        assert isinstance(result["TOTAL"][2020], xr.Dataset)

    def test_missing_contrail_vars(self, inv_dict_no_ac):
        """Tests missing contrail variables in config."""
        config = {"species": {"out": ["cont"]}, "aircraft": {"types": []}}
        with pytest.raises(ValueError, match="No ac data variable"):
            read_netcdf.split_inventory_by_aircraft(config, inv_dict_no_ac)


def _write_test_inventories(tmp_path: Path, years: list[int]) -> list[str]:
    """Write minimal test emission inventories for given years into tmp_path.

    Args:
        tmp_path (Path): Temporary directory for netCDF files.
        years (list[int]): Inventory years to create.

    Returns:
        list[str]: Filenames of the created netCDF inventory files.
    """
    files = []
    for year in years:
        fname = f"inv_{year}.nc"
        create_test_inv(year=year, size=10).to_netcdf(tmp_path / fname)
        files.append(fname)
    return files


def _write_test_evolution(
    tmp_path: Path, evo_type: str, start: int = 2000, end: int = 2070
) -> str:
    """Write a minimal evolution netCDF file of type 'norm' or 'scaling'.

    Args:
        tmp_path (Path): Temporary directory for the netCDF file.
        evo_type (str): Evolution type attribute ("norm" or "scaling").
        start (int): First year in evolution time coordinate.
        end (int): Last year (inclusive) in evolution time coordinate.

    Returns:
        str: Filename of the created evolution file.
    """
    years = [start, end]
    if evo_type == "norm":
        ds = xr.Dataset(
            {"fuel": ("time", [100.0, 200.0], {"units": "Tg"})},
            coords={"time": years},
            attrs={"Type": "norm"},
        )
    else:
        ds = xr.Dataset(
            {"scaling": ("time", [1.0, 2.0])},
            coords={"time": years},
            attrs={"Type": "scaling"},
        )
    fname = f"evo_{evo_type}.nc"
    ds.to_netcdf(tmp_path / fname)
    return fname


class TestOpenInventoriesTimeConstraints:
    """Tests time-range constraints enforced by open_inventories(config)."""

    @staticmethod
    def _build_config(
        tmp_path: Path,
        inv_files: list[str],
        time_range: list[int],
        evo_file: str | None = None,
    ) -> dict:
        """Build a minimal config dict for open_inventories.

        Args:
            tmp_path (Path): Directory holding inventory and evolution files.
            inv_files (list[str]): Inventory filenames.
            time_range (list[int]): Simulation ``[start, end, step]`` range.
            evo_file (str or None): Optional evolution filename.

        Returns:
            dict: Configuration dictionary suitable for open_inventories.
        """
        time_cfg: dict = {"dir": str(tmp_path), "range": time_range}
        if evo_file is not None:
            time_cfg["file"] = evo_file
        return {
            "species": {"inv": ["CO2"], "out": ["CO2"]},
            "inventories": {"dir": str(tmp_path), "files": inv_files},
            "time": time_cfg,
        }

    @pytest.mark.parametrize(
        "time_range",
        [
            [2010, 2021, 1],
            [2020, 2031, 1],
            [2010, 2031, 1],
        ],
    )
    def test_norm_single_inventory_extends_beyond_inv_year(
        self, tmp_path: Path, time_range: list[int]
    ):
        """Single-inventory normalization allows time_range beyond inv_year."""
        inv_files = _write_test_inventories(tmp_path, [2020])
        evo_file = _write_test_evolution(tmp_path, "norm")
        config = self._build_config(tmp_path, inv_files, time_range, evo_file)
        inv_dict = read_netcdf.open_inventories(config)
        assert list(inv_dict.keys()) == [2020]

    def test_norm_multiple_inventories_exact_bounds(self, tmp_path: Path):
        """Multi-inventory normalization passes when endpoints are inv_years."""
        inv_files = _write_test_inventories(tmp_path, [2020, 2050])
        evo_file = _write_test_evolution(tmp_path, "norm")
        config = self._build_config(tmp_path, inv_files, [2020, 2051, 1], evo_file)
        inv_dict = read_netcdf.open_inventories(config)
        assert list(inv_dict.keys()) == [2020, 2050]

    def test_norm_multiple_inventories_subset_exact_bounds(self, tmp_path: Path):
        """Multi-inventory normalization passes when overlapping subset bounds match."""
        inv_files = _write_test_inventories(tmp_path, [2020, 2030, 2050])
        evo_file = _write_test_evolution(tmp_path, "norm")
        config = self._build_config(tmp_path, inv_files, [2020, 2031, 1], evo_file)
        inv_dict = read_netcdf.open_inventories(config)
        assert list(inv_dict.keys()) == [2020, 2030]

    def test_norm_single_overlapping_inventory_allowed(self, tmp_path: Path):
        """When only one configured inventory overlaps time_range, norm is allowed."""
        inv_files = _write_test_inventories(tmp_path, [2020, 2050])
        evo_file = _write_test_evolution(tmp_path, "norm")
        config = self._build_config(tmp_path, inv_files, [2010, 2031, 1], evo_file)
        inv_dict = read_netcdf.open_inventories(config)
        assert list(inv_dict.keys()) == [2020]

    @pytest.mark.parametrize(
        "time_range",
        [
            [2010, 2051, 1],
            [2020, 2061, 1],
            [2010, 2061, 1],
        ],
    )
    def test_norm_multiple_inventories_outside_bounds_raises(
        self, tmp_path: Path, time_range: list[int]
    ):
        """Multi-inventory normalization raises IndexError beyond inventory range."""
        inv_files = _write_test_inventories(tmp_path, [2020, 2050])
        evo_file = _write_test_evolution(tmp_path, "norm")
        config = self._build_config(tmp_path, inv_files, time_range, evo_file)
        with pytest.raises(
            IndexError, match="time_range first and last year must be inventory years"
        ):
            read_netcdf.open_inventories(config)

    def test_scaling_single_inventory_outside_bounds_still_raises(self, tmp_path: Path):
        """Scaling still requires endpoint inventory years even for one inventory."""
        inv_files = _write_test_inventories(tmp_path, [2020])
        evo_file = _write_test_evolution(tmp_path, "scaling")
        config = self._build_config(tmp_path, inv_files, [2010, 2031, 1], evo_file)
        with pytest.raises(
            IndexError, match="time_range first and last year must be inventory years"
        ):
            read_netcdf.open_inventories(config)

    def test_scaling_multiple_inventories_exact_bounds(self, tmp_path: Path):
        """Scaling succeeds when first and last years of time_range match inv_years."""
        inv_files = _write_test_inventories(tmp_path, [2020, 2050])
        evo_file = _write_test_evolution(tmp_path, "scaling")
        config = self._build_config(tmp_path, inv_files, [2020, 2051, 1], evo_file)
        inv_dict = read_netcdf.open_inventories(config)
        assert list(inv_dict.keys()) == [2020, 2050]

    def test_no_evolution_outside_bounds_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        """Without evolution file, extending beyond inventories logs a warning."""
        inv_files = _write_test_inventories(tmp_path, [2020, 2050])
        config = self._build_config(tmp_path, inv_files, [2010, 2061, 1])
        with caplog.at_level(logging.WARNING):
            inv_dict = read_netcdf.open_inventories(config)
        assert list(inv_dict.keys()) == [2020, 2050]
        assert "partly outside interval of inventories" in caplog.text
