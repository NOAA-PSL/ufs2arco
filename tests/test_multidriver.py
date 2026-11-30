from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import yaml
import xarray as xr

from ufs2arco.multidriver import MultiDriver


def _write_multi_recipe(path, target_name="anemoi"):
    recipe = {
        "mover": {"name": "datamover", "batch_size": 1},
        "directories": {"zarr": "/tmp/out.zarr", "cache": "/tmp/cache", "logs": "/tmp/logs"},
        "multisource": [
            {"source": {"name": "aws_gefs_archive"}},
            {"source": {"name": "aws_gefs_archive"}},
        ],
        "target": {"name": target_name, "chunks": {"t0": 1}},
    }
    with open(path, "w") as f:
        yaml.safe_dump(recipe, f)


class _Mover:
    start = 0

    def __init__(self, xds, missing=()):
        self.xds = xds
        self.missing_sample_dims = list(missing)
        self.cleared = []

    def __len__(self):
        return 1

    def __next__(self):
        return self.xds

    def create_container(self):
        return self.xds

    def clear_cache(self, batch_idx):
        self.cleared.append(batch_idx)

    def find_my_region(self, _xds):
        return {"time": slice(0, 1)}


def _driver(tmp_path, movers):
    target = MagicMock()
    target.store_path = str(tmp_path / "out.zarr")
    target.renamed_sample_dims = ("time",)
    target.merge_multisource.side_effect = lambda dslist, **kwargs: xr.merge(dslist)
    target.prepare_static_masks.side_effect = lambda xds: xds

    d = MultiDriver.__new__(MultiDriver)
    d.movers = movers
    d.targets = [target] * len(movers)
    d.topo = SimpleNamespace(
        is_root=True,
        rank=0,
        gather=lambda value: [value],
        broadcast=lambda value: value,
        barrier=lambda: None,
    )
    d.setup = MagicMock()
    d._validate_static_masks_collectively = MagicMock()
    d.report_missing_data = MagicMock()
    d.finalize_attributes = MagicMock()
    return d


def _sample():
    return xr.Dataset({"a": ("time", [1.0])}, coords={"time": [0]})


def test_init_transformer_prefers_common_over_unique(tmp_path):
    cfg = tmp_path / "multi.yaml"
    _write_multi_recipe(cfg)
    with open(cfg, "r") as f:
        recipe = yaml.safe_load(f)
    recipe["transforms"] = {"divide": {"a": 2}}
    recipe["multisource"][0]["transforms"] = {"divide": {"a": 99}}
    with open(cfg, "w") as f:
        yaml.safe_dump(recipe, f)
    d = MultiDriver(str(cfg))
    d.config = recipe
    d._init_transformer()
    assert d.transformers[0] is not None
    # common transforms overwrite conflicting keys from unique transforms
    assert d.transformers[0].options["divide"] == {"a": 2}


def test_init_target_rejects_non_anemoi_target(tmp_path):
    cfg = tmp_path / "multi.yaml"
    _write_multi_recipe(cfg, target_name="base")
    d = MultiDriver(str(cfg))
    d.sources = [object(), object()]
    with pytest.raises(NotImplementedError, match="only work with Anemoi"):
        d._init_target()


def test_init_transformer_sets_none_when_no_transforms(tmp_path):
    cfg = tmp_path / "multi.yaml"
    _write_multi_recipe(cfg)
    d = MultiDriver(str(cfg))
    d._init_transformer()
    assert d.transformers == [None, None]


def test_run_skips_write_when_any_source_missing(tmp_path, monkeypatch):
    missing = {"time": 0}
    ok, empty = _Mover(_sample()), _Mover(xr.Dataset(), missing=[missing])
    d = _driver(tmp_path, [ok, empty])
    d.write_container = MagicMock()
    write = MagicMock()
    monkeypatch.setattr(xr.Dataset, "to_zarr", write)

    d.run(overwrite=False)

    write.assert_not_called()
    d.target.merge_multisource.assert_not_called()
    d.report_missing_data.assert_called_once_with([missing], resume=False)
    assert ok.cleared == empty.cleared == [0]


def test_write_container_merges_sources_into_store(tmp_path):
    d = _driver(tmp_path, [_Mover(_sample()), _Mover(_sample())])

    d.write_container(overwrite=False)

    d.target.merge_multisource.assert_called_once()
    assert d.target.merge_multisource.call_args.kwargs == {"apply_masks": False}
    stored = xr.open_zarr(d.store_path)
    assert "a" in stored
    np.testing.assert_array_equal(stored["time"], [0])


def _forecast(t0, fhr):
    return {
        "name": "aws_hrrr_archive",
        "variables": ["t2m"],
        "t0": {"start": t0[0], "end": t0[1], "freq": "6h"},
        "fhr": {"start": fhr[0], "end": fhr[-1], "step": 6},
    }


def _init_sources(tmp_path, *entries):
    recipe = {
        "mover": {"name": "datamover", "batch_size": 1},
        "directories": {
            "zarr": str(tmp_path / "out.zarr"),
            "cache": str(tmp_path / "cache"),
            "logs": str(tmp_path / "logs"),
        },
        "multisource": [{"source": entry} for entry in entries],
        "target": {"name": "anemoi", "chunks": {"time": 1}},
    }
    path = tmp_path / "multi.yaml"
    path.write_text(yaml.safe_dump(recipe))
    MultiDriver(str(path))._init_source()


def test_offset_cycles_with_the_same_valid_time_are_compatible(tmp_path):
    _init_sources(
        tmp_path,
        _forecast(("2015-02-01T06", "2015-02-02T18"), (0,)),
        _forecast(("2015-02-01T00", "2015-02-02T12"), (6,)),
    )


def test_different_valid_times_are_rejected(tmp_path):
    t0 = ("2015-02-01T06", "2015-02-02T18")
    with pytest.raises(ValueError, match="valid time"):
        _init_sources(tmp_path, _forecast(t0, (0,)), _forecast(t0, (6,)))


def test_multiple_forecast_hours_require_the_same_t0(tmp_path):
    with pytest.raises(ValueError, match="sample dimension 't0'"):
        _init_sources(
            tmp_path,
            _forecast(("2015-02-01T06", "2015-02-01T12"), (0, 6)),
            _forecast(("2015-02-01T00", "2015-02-01T06"), (6, 12)),
        )
