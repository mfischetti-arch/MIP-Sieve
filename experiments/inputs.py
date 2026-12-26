"""Input data of the experiments, as written by prepare_data.py. MIP_SIEVE_DATA overrides the default folder."""
import hashlib
import io
import json
import os
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MIP_SIEVE_DATA", HERE / "data"))
PANELS = HERE / "panels"

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k = ctypes.WinDLL("kernel32", use_last_error=True)
    _k.GetCurrentProcess.restype = wintypes.HANDLE
    _k.SetProcessAffinityMask.argtypes = wintypes.HANDLE, ctypes.c_size_t
    _k.GetProcessAffinityMask.argtypes = wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)

    def _set(pid, cores):
        assert pid == 0
        if not _k.SetProcessAffinityMask(_k.GetCurrentProcess(), sum(1 << c for c in cores)):
            raise ctypes.WinError(ctypes.get_last_error())

    def _get(pid):
        assert pid == 0
        mine, system = ctypes.c_size_t(), ctypes.c_size_t()
        if not _k.GetProcessAffinityMask(_k.GetCurrentProcess(), ctypes.byref(mine), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        return {c for c in range(64) if mine.value >> c & 1}

    os.sched_setaffinity, os.sched_getaffinity = _set, _get
elif not hasattr(os, "sched_setaffinity"):
    raise SystemExit("The experiments pin each process to a core, which needs Linux or Windows")


def read(name):
    path = DATA / name
    if not path.exists():
        raise SystemExit(f"{path} is missing, run prepare_data.py first")
    return path.read_bytes()


def panel():
    """The 80 inputs of the first campaign: packing, MINLPLib squfl and side constraints."""
    return json.loads(read("panel.json"))


def listing(name):
    return json.loads((PANELS / name).read_text(encoding="utf-8"))


def packing20():
    """Twenty more weight vectors, used in the L and T formulations."""
    with zipfile.ZipFile(io.BytesIO(read("packing20.zip"))) as z:
        rows = [dict(r, text=z.read(r["key"]).decode()) for r in listing("packing20.json")]
    assert all(hashlib.sha256(r["text"].encode()).hexdigest() == r["sha"] for r in rows)
    return rows


def members(name, listed, key, digest):
    """Path of an archive in DATA, after checking every listed member against its digest."""
    with zipfile.ZipFile(io.BytesIO(read(name))) as z:
        for r in listed:
            assert hashlib.sha256(z.read(r[key])).hexdigest() == r[digest], r[key]
    return str(DATA / name)
