import logging
import shutil
from pathlib import Path

import numpy as np
import xarray as xr
import zarr
from ufs2arco.targets.base import Target


logger = logging.getLogger("ufs2arco")


class Vx(Target):
    """
    Store forecast data in a WxVX-compatible Zarr structure.

    Converts:
        (t0, fhr, y, x)

    To:
        (time, latitude, longitude)
    """

    def finalize(self, topo) -> None:
        super().finalize(topo)

        if not topo.is_root:
            return

        store_path = Path(self.store_path)
        temp_path = store_path.with_name(f"{store_path.name}.vx_tmp")

        if temp_path.exists():
            shutil.rmtree(temp_path)

        xds = xr.open_zarr(store_path, decode_timedelta=True)

        if xds.sizes.get("t0", 0) != 1:
            raise ValueError(
                f"{self.name}.finalize requires exactly one t0 value, "
                f"but found {xds.sizes.get('t0', 0)}."
            )

        required = {"t0", "fhr", "latitude", "longitude"}
        missing = required.difference(xds.variables)

        if missing:
            raise KeyError(
                f"{self.name}.finalize is missing required variables: "
                f"{sorted(missing)}"
            )

        time_values = (
            xds["t0"].values[0]
            + xds["fhr"].values.astype("timedelta64[h]")
        ).astype("datetime64[ns]")

        latitude_values = xds["latitude"].values
        longitude_values = xds["longitude"].values

        ny, nx = latitude_values.shape
        data_vars = {}

        for var_name, var in xds.data_vars.items():
            if set(var.dims) != {"t0", "fhr", "y", "x"}:
                logger.info(
                    f"{self.name}.finalize: skipping {var_name} "
                    f"with dimensions {var.dims}"
                )
                continue

            logger.info(f"{self.name}.finalize: adding {var_name}")

            new_var = xr.DataArray(
                var.isel(t0=0, drop=True)
                .transpose("fhr", "y", "x")
                .data,
                dims=("time", "latitude", "longitude"),
                coords={
                    "time": ("time", time_values),
                },
                name=var_name,
                attrs=dict(var.attrs),
            )

            new_var.attrs.pop("coordinates", None)
            data_vars[var_name] = new_var

        if not data_vars:
            raise ValueError(
                f"{self.name}.finalize found no variables with dimensions "
                "('t0', 'fhr', 'y', 'x')."
            )

        output = xr.Dataset(
            data_vars=data_vars,
            coords={
                "time": ("time", time_values),
                "forecast_reference_time": np.datetime64(
                    xds["t0"].values[0]
                ),
                "latitude": (
                    ("latitude", "longitude"),
                    latitude_values,
                ),
                "longitude": (
                    ("latitude", "longitude"),
                    longitude_values,
                ),
            },
            attrs=dict(xds.attrs),
        )

        output["time"].attrs = {
            "axis": "T",
            "standard_name": "time",
            "long_name": "valid time",
        }

        output["latitude"].attrs = {
            "standard_name": "latitude",
            "units": "degrees_north",
        }

        output["longitude"].attrs = {
            "standard_name": "longitude",
            "units": "degrees_east",
        }

        output.attrs["forecast_reference_time"] = str(
            xds["t0"].values[0]
        ) #could be an attr section of the yaml instead of here?  did user supply it
        #if not add it in attr section of yaml
        output.attrs["Conventions"] = "CF-1.8"

        for var_name in output.variables:
            output[var_name].encoding = {}

        encoding = {
            var_name: {"chunks": (1, ny, nx)}
            for var_name in output.data_vars
        }
        encoding["latitude"] = {"chunks": (ny, nx)}
        encoding["longitude"] = {"chunks": (ny, nx)}

        output.to_zarr(
            temp_path,
            mode="w",
            consolidated=True,
            zarr_format=2,
            encoding=encoding,
        )

        z = zarr.open(temp_path, mode="a")

        z.attrs["forecast_reference_time"] = str(
            xds["t0"].values[0]
        )

        z.attrs["Conventions"] = "CF-1.8"

        xds.close()
        output.close()

        shutil.rmtree(store_path)
        del z
        temp_path.rename(store_path)

        logger.info(
            f"{self.name}.finalize: WxVX-compatible dataset written to "
            f"{store_path}"
        )
        #someone added an accumulate option but can only use it with cloud zarrs? potentially
        #in the repe- look into this 
        #ifs or ecmwf-aifs to load for verification?
        #nested-eagle might go away eventually. what do we want to do about potential one-off 
        #datsets used only for testing, not operational like ecmwf-aifs