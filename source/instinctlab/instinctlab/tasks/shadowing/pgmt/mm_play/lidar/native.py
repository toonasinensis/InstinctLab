import ctypes
import numpy as np
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path


@cache
def kernels():
    with tempfile.TemporaryDirectory(prefix="mm_play_lidar_") as directory:
        library = Path(directory) / "kernels.so"
        sources = [str(Path(__file__).with_name(name)) for name in ("fusion.cpp", "heightfield.cpp")]
        build = subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-shared", "-fPIC", *sources, "-o", str(library)],
            capture_output=True,
            text=True,
        )
        if build.returncode:
            raise RuntimeError(f"Building mm_play LiDAR kernels failed: {build.stderr.strip()}")
        module = ctypes.CDLL(str(library))
    floats = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    doubles = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    real, integer = ctypes.c_double, ctypes.c_int
    module.fuse.argtypes = [floats, integer, floats, real, real, real, integer, ctypes.c_float, floats, floats]
    module.fuse.restype = None
    module.intersect_heightfield.argtypes = [
        floats,
        integer,
        integer,
        doubles,
        doubles,
        doubles,
        integer,
        integer,
        real,
        ints,
        doubles,
    ]
    module.intersect_heightfield.restype = None
    return module
