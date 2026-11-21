"""Load the dumps written by tools/rse_dump.py."""
from __future__ import annotations

import json
import os
import pathlib
import struct
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = pathlib.Path(os.environ.get("RSE_DATA", REPO_ROOT / "data"))
NOTES_FILE = "notes.json"
INVALID_RAW = 0xFFFF

_HEADER = struct.Struct("<4sHHIIIIIIIqI")  # must match HEADER in tools/rse_dump.py
_HEADER_V2 = struct.Struct("<II")          # version 2 only: n_results, fft_n


@dataclass
class Capture:
    """One recording. Times are in seconds from its first sample, and slices keep those times."""

    name: str
    t: np.ndarray
    raw: np.ndarray  # ADC codes as recorded, with 0xFFFF marking an invalid sample
    mv: np.ndarray | None = None  # calibrated millivolts, NaN where unavailable
    meta: dict = field(default_factory=dict)  # sample_hz, overflows and invalid from the .bin file

    @cached_property
    def x(self) -> np.ndarray:
        """Signal in ADC counts as floats, with invalid samples interpolated."""
        x = self.raw.astype(float)
        bad = self.raw == INVALID_RAW
        if bad.any() and not bad.all():
            idx = np.arange(len(x))
            x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
        return x

    @cached_property
    def fs(self) -> float:
        """Sample rate fitted from the timestamps."""
        if len(self.t) < 2:
            return float(self.meta.get("sample_hz", 5000.0))
        return float((len(self.t) - 1) / (self.t[-1] - self.t[0]))

    @property
    def n(self) -> int:
        return len(self.t)

    @property
    def duration(self) -> float:
        return self.n / self.fs

    @cached_property
    def df(self) -> pd.DataFrame:
        """The capture as a pandas DataFrame, indexed by time."""
        cols = {"raw": self.raw, "x": self.x}
        if self.mv is not None:
            cols["mv"] = self.mv
        return pd.DataFrame(cols, index=pd.Index(self.t, name="t"))

    def slice(self, t0=None, t1=None) -> "Capture":
        """The part of the capture between two times."""
        i0 = 0 if t0 is None else int(np.searchsorted(self.t, t0))
        i1 = self.n if t1 is None else int(np.searchsorted(self.t, t1, side="right"))
        mv = None if self.mv is None else self.mv[i0:i1]
        return Capture(self.name, self.t[i0:i1], self.raw[i0:i1], mv, self.meta)

    def __repr__(self):
        return f"Capture({self.name!r}, {self.n} samples, {self.duration:.2f} s, {self.fs:.1f} Hz)"


def list_captures(data_dir=None) -> list[pathlib.Path]:
    """All CSV dumps, newest first."""
    data_dir = pathlib.Path(data_dir) if data_dir else DATA_DIR
    return sorted(data_dir.glob("dump_*.csv"), key=lambda p: p.name, reverse=True)


def load(which="latest", data_dir=None) -> Capture:
    """Load a dump. ``which`` is "latest", part of a file name such as "112418", or a path."""
    path = _resolve(which, data_dir)
    df = pd.read_csv(path, dtype={"t_s": np.float64, "raw": np.int32, "mv": np.float64})
    t = df["t_s"].to_numpy()
    meta = _read_sidecar(path.with_suffix(".bin"))
    if len(t):
        meta["t0_s"] = float(t[0])
        t = t - t[0]
    return Capture(path.stem, t, df["raw"].to_numpy(), df["mv"].to_numpy(), meta)


def _resolve(which, data_dir) -> pathlib.Path:
    if isinstance(which, pathlib.Path):
        return which
    files = list_captures(data_dir)
    folder = data_dir or DATA_DIR
    if which == "latest":
        if not files:
            raise FileNotFoundError(f"No dumps in {folder}")
        return files[0]
    if pathlib.Path(which).exists():
        return pathlib.Path(which)
    matches = [f for f in files if which in f.name]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No dump matching {which!r} in {folder}")
    raise ValueError(f"{which!r} matches {len(matches)} dumps")


def _read_sidecar(path: pathlib.Path) -> dict:
    """Read what the CSV cannot hold from the matching .bin header."""
    if not path.exists() or path.stat().st_size < _HEADER.size:
        return {}
    with path.open("rb") as f:
        fields = _HEADER.unpack(f.read(_HEADER.size))
        extra = f.read(_HEADER_V2.size) if fields[1] >= 2 else b""
    if fields[0] != b"RSE1" or fields[1] not in (1, 2):
        return {}
    meta = {"sample_hz": fields[3], "first_sample": fields[4], "overflows": fields[7], "invalid": fields[8]}
    if len(extra) == _HEADER_V2.size:
        meta["n_results"], meta["fft_n"] = _HEADER_V2.unpack(extra)
    return meta


def load_results(cap: Capture, data_dir=None) -> pd.DataFrame | None:
    """The estimators' records saved with a capture (est_<stamp>.csv), or None if it has none.
    Times are moved onto the capture's time axis (seconds from its first sample)."""
    folder = pathlib.Path(data_dir) if data_dir else DATA_DIR
    path = folder / f"est_{cap.name.removeprefix('dump_')}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    df["t"] = df["t_s"] - cap.meta.get("t0_s", 0.0)
    return df


def get_notes(data_dir=None) -> dict:
    path = (pathlib.Path(data_dir) if data_dir else DATA_DIR) / NOTES_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def set_note(name: str, text: str, data_dir=None):
    """Save a note for a dump in data/notes.json. Empty text removes it."""
    notes = get_notes(data_dir)
    if text:
        notes[name] = text
    else:
        notes.pop(name, None)
    path = (pathlib.Path(data_dir) if data_dir else DATA_DIR) / NOTES_FILE
    path.write_text(json.dumps(notes, indent=1, sort_keys=True))
