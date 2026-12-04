import ctypes as ct
import numpy as np
from contextlib import contextmanager
from os import fsencode

NEUTRAL = (0.0,) * 6
CONTROL_DT = 0.02
POINTS = 12


class MotionMatcher:
    def __init__(self, library, package):
        self.lib = ct.CDLL(str(library))
        self.error = ct.create_string_buffer(1024)
        functions = {
            "open": (ct.c_void_p, (ct.c_char_p, ct.c_char_p)),
            "close": (None, (ct.c_void_p,)),
            "joint_count": (ct.c_uint32, (ct.c_void_p,)),
            "joint_name": (ct.c_char_p, (ct.c_void_p, ct.c_uint32)),
            "reset": (ct.c_int, (ct.c_void_p, ct.c_char_p)),
            "tick": (
                ct.c_int,
                (ct.c_void_p, ct.POINTER(ct.c_double), ct.c_uint64, ct.POINTER(ct.c_double), ct.c_char_p),
            ),
        }
        for name, (result, arguments) in functions.items():
            function = getattr(self.lib, f"mm_play_{name}")
            function.restype = result
            function.argtypes = arguments
        self.package = package

    @contextmanager
    def open(self, joint_names):
        self.handle = self.lib.mm_play_open(fsencode(self.package), self.error)
        if not self.handle:
            raise RuntimeError(self.error.value.decode())
        try:
            count = self.lib.mm_play_joint_count(self.handle)
            package_names = [self.lib.mm_play_joint_name(self.handle, index).decode() for index in range(count)]
            if len(joint_names) != count or set(package_names) != set(joint_names):
                raise ValueError("The MM package and checkpoint joint names differ")
            self.joint_indices = [package_names.index(name) for name in joint_names]
            self.window = np.empty((POINTS, 7 + count), dtype=np.float64)
            yield self
        finally:
            self.lib.mm_play_close(self.handle)

    def reset(self):
        if self.lib.mm_play_reset(self.handle, self.error):
            raise RuntimeError(self.error.value.decode())
        return self.tick()

    def tick(self, axes=NEUTRAL, buttons=0):
        values = (ct.c_double * 6)(*axes)
        output = self.window.ctypes.data_as(ct.POINTER(ct.c_double))
        if self.lib.mm_play_tick(self.handle, values, buttons, output, self.error):
            raise RuntimeError(self.error.value.decode())
        if not np.isfinite(self.window).all():
            raise FloatingPointError("MM returned nonfinite reference poses")
        return self.window[:, :3], self.window[:, 3:7], self.window[:, 7:][:, self.joint_indices]
