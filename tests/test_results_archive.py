import pytest

from pf.artifacts import sha256
from pipelines import results_archive as ra


def test_pack_unpack_roundtrip(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    for name in ("artifacts/backtest/abc/periods.parquet", "artifacts/options/overlay_decisions.parquet"):
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_bytes(b"dane")
    out = ra.pack(src, tmp_path / "a.zip")
    assert ra.unpack(out, sha256(out), dst) == 1             # wejście backtestu zostaje w Gicie
    assert (dst / "artifacts/backtest/abc/periods.parquet").read_bytes() == b"dane"
    with pytest.raises(ValueError):
        ra.unpack(out, "0" * 64, dst)
