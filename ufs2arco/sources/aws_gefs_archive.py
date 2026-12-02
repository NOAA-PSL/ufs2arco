import logging
from typing import Optional

import numpy as np
import pandas as pd
import xarray as xr

from ufs2arco.sources import Source, NOAAGribForecastData

logger = logging.getLogger("ufs2arco")

class AWSGEFSArchive(NOAAGribForecastData, Source):
    """Access NOAA's forecast archive from the Global Ensemble Forecast System (GEFS) at s3://noaa-gefs-pds."""

    sample_dims = ("t0", "fhr", "member")
    horizontal_dims = ("latitude", "longitude")
    file_suffixes = ("a", "b")
    static_vars = ("lsm", "orog")

    # variables in the 0.25 degree pgrb2s files, the only 0.25 degree product on s3://noaa-gefs-pds
    variables_0p25 = ("sp", "orog", "t2m", "d2m", "r2", "u10", "v10", "pwat", "prmsl")
    first_0p25_t0 = pd.Timestamp("2020-09-23T12")

    @property
    def available_variables(self) -> tuple:
        if getattr(self, "resolution", "0p50") == "0p25":
            return self.variables_0p25
        return super().available_variables

    @property
    def available_levels(self) -> tuple:
        return (
            10, 20, 30, 50, 70,
            100, 150, 200, 250, 300, 350, 400, 450,
            500, 550, 600, 650, 700, 750, 800, 850,
            900, 925, 950, 975, 1000,
        )

    @property
    def rename(self) -> dict:
        return {
            "time": "t0",
            "step": "lead_time",
            "isobaricInhPa": "level",
        }

    def __init__(
        self,
        t0: dict,
        fhr: dict,
        member: dict,
        variables: Optional[list | tuple] = None,
        levels: Optional[list | tuple] = None,
        use_nearest_levels: Optional[bool] = False,
        slices: Optional[dict] = None,
        accum_hrs: Optional[dict] = None,
        resolution: Optional[str] = "0p50",
    ) -> None:
        """
        Args:
            t0 (dict): Dictionary with start and end times for initial conditions, and e.g. "freq=6h". All options get passed to ``pandas.date_range``.
            fhr (dict): Dictionary with 'start', 'end', and 'step' forecast hours.
            member (dict): Dictionary with 'start', 'end', and 'step' ensemble members.
            variables (list, tuple, optional): variables to grab
            levels (list, tuple, optional): vertical levels to grab
            use_nearest_levels (bool, optional): if True, all level selection with
                ``xarray.Dataset.sel(level=levels, method="nearest")``
            slices (dict, optional): either "sel" or "isel", with slice, passed to xarray
            accum_hrs (dict, optional): period in hours over which to accumulate accumulated variables, e.g.
                {"accum_tp": 1}
                would be the same as passing filter_by_keys={"stepRange": "5-6"}
                when reading fhr 6 data using xarray and cfgrib
            resolution (str, optional): "0p50" (default, pgrb2a/pgrb2b files) or "0p25"
                (pgrb2s files, surface variables only, t0 >= 2020-09-23T12)
        """
        if resolution not in ("0p50", "0p25"):
            raise ValueError(f"AWSGEFSArchive: resolution must be '0p50' or '0p25', got {resolution}")
        self.resolution = resolution

        self.t0 = pd.date_range(**t0)
        self.fhr = np.arange(fhr["start"], fhr["end"] + 1, fhr["step"])
        self.member = np.arange(member["start"], member["end"] + 1, member["step"])

        if resolution == "0p25":
            if self.t0.min() < self.first_0p25_t0:
                raise ValueError(f"AWSGEFSArchive: resolution='0p25' only available for t0 >= {self.first_0p25_t0}")
            if variables is not None:
                missing = [v for v in variables if v not in self.variables_0p25]
                if len(missing) > 0:
                    raise ValueError(
                        f"AWSGEFSArchive: variables {missing} not available with resolution='0p25'. "
                        f"Available: {self.variables_0p25}"
                    )
            self.file_suffixes = ("s",)
            self.static_vars = ("orog",)
        super().__init__(
            variables=variables,
            levels=levels,
            use_nearest_levels=use_nearest_levels,
            slices=slices,
            accum_hrs=accum_hrs,
        )

        if resolution == "0p25":
            for v in self.variables_0p25:
                self._varmeta[v]["file_suffixes"] = ["s"]


    def _build_path(
        self,
        t0: pd.Timestamp,
        member: int,
        fhr: int,
        file_suffix: str,
    ) -> str:
        """
        Build the file path to a GEFS GRIB file on AWS.

        Args:
            t0 (pd.Timestamp): The initial condition timestamp.
            member (int): The ensemble member ID.
            fhr (int): The forecast hour.
            file_suffix (str): For GEFS, 'a' or 'b' (0p50), or 's' (0p25).

        Returns:
            str: The constructed file path.
        """
        c_or_p = "c" if member == 0 else "p"
        bucket = f"s3://noaa-gefs-pds"
        outer = f"gefs.{t0.year:04d}{t0.month:02d}{t0.day:02d}/{t0.hour:02d}"
        if self.resolution == "0p25":
            middle = f"atmos/pgrb2{file_suffix}p25/"
            fname = f"ge{c_or_p}{member:02d}.t{t0.hour:02d}z.pgrb2{file_suffix}.0p25.f{fhr:03d}"
        # Thanks to Herbie for figuring these out
        elif t0 < pd.Timestamp("2018-07-27"):
            middle = ""
            fname = f"ge{c_or_p}{member:02d}.t{t0.hour:02d}z.pgrb2{file_suffix}f{fhr:03d}"
        elif t0 < pd.Timestamp("2020-09-23T12"):
            middle = f"pgrb2{file_suffix}/"
            fname = f"ge{c_or_p}{member:02d}.t{t0.hour:02d}z.pgrb2{file_suffix}f{fhr:02d}"
        else:
            middle = f"atmos/pgrb2{file_suffix}p5/"
            fname = f"ge{c_or_p}{member:02d}.t{t0.hour:02d}z.pgrb2{file_suffix}.0p50.f{fhr:03d}"
        fullpath = f"filecache::{bucket}/{outer}/{middle}{fname}"
        logger.debug(f"{self.name}._build_path: reading {fullpath}")
        return fullpath
