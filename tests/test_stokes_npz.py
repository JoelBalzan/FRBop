import logging
import types

import numpy as np
import pytest

from frbop.rmop.data_io import load_stokes_data
from frbop.snop.snop_cli import _write_stokes_archive
from frbop.utils.stokes_io import (derive_axes_from_metadata, extract_stokes_components,
                                   load_stokes_cube_from_npz)
from frbop.utils.stokes_npz import read_stokes_npz, write_stokes_npz


@pytest.fixture
def cube():
    rng = np.random.default_rng(2)
    freq = 1100.0 - np.arange(8)           # high to low, as ILEX writes
    time = 0.05 * np.arange(20)
    return rng.normal(size=(4, 8, 20)), freq, time


def test_round_trip(tmp_path, cube):
    dspec, freq, time = cube
    path = write_stokes_npz(tmp_path / "a_stokes.npz", dspec, freq, time, label="A", rm_applied=3.0,
                            params={"General": {"bw": "336"}})
    out, f, t, meta = read_stokes_npz(path)
    np.testing.assert_allclose(out, dspec, rtol=1e-6)
    np.testing.assert_array_equal(f, freq)
    np.testing.assert_array_equal(t, time)
    assert meta["label"] == "A" and meta["rm_applied"] == 3.0 and meta["params"]["General"]["bw"] == "336"


def test_dmop_reader_accepts_archive(tmp_path, cube):
    dspec, freq, time = cube
    path = write_stokes_npz(tmp_path / "a_stokes.npz", dspec, freq, time)
    raw, meta = load_stokes_cube_from_npz(path)
    i, q, u, v, aligned, order = extract_stokes_components(raw, meta.get("pol_order"),
                                                           meta.get("nchan"), meta.get("nsamp"))
    assert order == "IQUV" and aligned.shape == dspec.shape
    f, t = derive_axes_from_metadata(meta, 8, 20)
    np.testing.assert_array_equal(f, freq)
    np.testing.assert_array_equal(t, time)


def test_rmop_loader_takes_axes_from_archive(tmp_path, cube):
    dspec, freq, time = cube
    path = write_stokes_npz(tmp_path / "a_stokes.npz", dspec, freq, time)
    freq_hz, i, q, u, v, t = load_stokes_data(cube_file=str(path))
    np.testing.assert_allclose(freq_hz, freq * 1e6)
    np.testing.assert_allclose(t, time * 1e-3)        # rmop works in seconds
    np.testing.assert_allclose(v, dspec[3], rtol=1e-6)


def test_snop_writes_archive(tmp_path, cube):
    dspec, freq, time = cube
    seen = {}

    def get_data(keys, stk_debias=False, get=True):
        seen["stk_debias"] = stk_debias
        return {"dsI": dspec[0], "dsQ": dspec[1], "dsU": dspec[2], "dsV": dspec[3], "freq": freq, "time": time}

    frb = types.SimpleNamespace(get_data=get_data, par=types.SimpleNamespace(RM=12.0))
    path = _write_stokes_archive(frb, str(tmp_path), "FRB_X", True, {"General": {"label": "FRB X"}},
                                 logging.getLogger("test"))
    out, f, _, meta = read_stokes_npz(path)
    assert seen["stk_debias"] is True and meta["source"] == "snop" and meta["rm_applied"] == 12.0
    np.testing.assert_allclose(out, dspec, rtol=1e-6)
    np.testing.assert_array_equal(f, freq)


def test_load_dspec_with_axes_and_rm_evolution(tmp_path, cube):
    from frbop.rmop.rm_evolution import load_cube
    from frbop.utils.stokes_io import load_dspec_with_axes

    dspec, freq, time = cube
    mask = np.zeros(8, bool)
    mask[2] = True
    npz = write_stokes_npz(tmp_path / "a_stokes.npz", dspec, freq, time, chan_mask=mask)
    for name, arr in (("ds", dspec), ("f", freq), ("t", time), ("m", mask)):
        np.save(tmp_path / f"{name}.npy", arr)
    data, f, t, m = load_dspec_with_axes(str(npz))
    np.testing.assert_array_equal(m, mask)
    with pytest.raises(ValueError):
        load_dspec_with_axes(str(tmp_path / "ds.npy"))

    f1, ds1, t1 = load_cube(str(tmp_path / "ds.npy"), str(tmp_path / "f.npy"), str(tmp_path / "t.npy"),
                            str(tmp_path / "m.npy"))
    f2, ds2, t2 = load_cube(str(npz), None, None)
    np.testing.assert_array_equal(f1, f2)
    np.testing.assert_array_equal(t1, t2)
    np.testing.assert_allclose(ds2, ds1, rtol=1e-6)    # same flagged channel is NaN in both
