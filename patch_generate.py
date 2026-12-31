#!/usr/bin/env python3
"""Patch RD-Agent's factor_data_template/generate.py to fix the daily_pv_debug
KeyError. RD-Agent's original generate.py indexes the 2018-2019 debug window with
the first 100 symbols of the FULL universe; symbols absent from the debug window
cause `KeyError: ... not in index`. We intersect the selection with symbols that
actually exist in the debug window."""
import os
import sys


def find_generate_path() -> str:
    """Locate rdagent's generate.py robustly. rdagent is a NAMESPACE package
    (no __init__.py), so __file__ is None. Use __path__ instead."""
    import rdagent

    for base in rdagent.__path__:  # type: ignore[attr-defined]
        cand = os.path.join(
            base,
            "scenarios",
            "qlib",
            "experiment",
            "factor_data_template",
            "generate.py",
        )
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("Could not locate rdagent factor_data_template/generate.py")


def main() -> int:
    path = find_generate_path()
    print(f"generate.py at: {path}")
    src = open(path).read()

    old = '''data = (
    (
        D.features(instruments, fields, start_time="2018-01-01", end_time="2019-12-31", freq="day")
        .swaplevel()
        .sort_index()
    )
    .swaplevel()
    .loc[data.reset_index()["instrument"].unique()[:100]]
    .swaplevel()
    .sort_index()
)

data.to_hdf("./daily_pv_debug.h5", key="data")'''

    new = '''dbg = (
    (
        D.features(instruments, fields, start_time="2018-01-01", end_time="2019-12-31", freq="day")
        .swaplevel()
        .sort_index()
    )
    .swaplevel()
)
# dbg index is now (instrument, datetime); instrument is level 0.
# Only keep symbols that actually exist in the debug window (avoid KeyError).
dbg_syms = set(dbg.index.get_level_values(0).unique())
sel = [s for s in data.reset_index()["instrument"].unique()[:100] if s in dbg_syms]
dbg = dbg.loc[sel].swaplevel().sort_index()

dbg.to_hdf("./daily_pv_debug.h5", key="data")'''

    if old in src:
        src = src.replace(old, new)
        open(path, "w").write(src)
        print("PATCHED generate.py OK")
        return 0
    print("WARNING: old block not found; generate.py may already be patched. Skipping.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
