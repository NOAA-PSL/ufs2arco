import xarray as xr


def accum_tp_to_6h(zarr_path):

    print(f"Running accum_tp_to_6h on {zarr_path}")

    xds = xr.open_zarr(zarr_path)

    if "accum_tp" not in xds:
        return

    cumulative = xds["accum_tp"]

    if "time" not in cumulative.dims:
        raise ValueError(
            "'accum_tp' must have a 'time' dimension."
        )

    first_interval = cumulative.isel(time=slice(0, 1))

    later_intervals = cumulative.diff(
        "time",
        label="upper",
    )

    precip_6h = xr.concat(
        [first_interval, later_intervals],
        dim="time",
    )

    precip_6h = precip_6h.clip(min=0)

    cumulative_backup = cumulative.rename(
        "accum_tp_cumulative"
    )

    cumulative_backup.attrs = cumulative.attrs.copy()
    cumulative_backup.attrs["long_name"] = (
        "Total precipitation accumulated since forecast initialization"
    )

    precip_6h.attrs = cumulative.attrs.copy()
    precip_6h.attrs.update(
        {
            "long_name": (
                "Total precipitation accumulated over previous 6 hours"
            ),
            "accumulation_hours": 6,
            "postprocessing": (
                "First forecast value retained; subsequent values "
                "calculated by differencing consecutive cumulative "
                "forecast accumulations."
            ),
        }
    )

    print("Writing accum_tp_cumulative...")
    print("Writing accum_tp...")

    cumulative_backup.to_dataset().to_zarr(
        zarr_path,
        mode="a",
    )

    precip_6h.rename("accum_tp").to_dataset().to_zarr(
        zarr_path,
        mode="a",
    )

    xds.close()