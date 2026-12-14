from __future__ import annotations

from contextlib import ExitStack, contextmanager
import ctypes
import os
from pathlib import Path

import numpy as np


def _validate_convolution_mode(mode: str) -> str:
    if not isinstance(mode, str) or mode not in {"auto", "direct", "winograd", "im2col"}:
        raise ValueError(f"unsupported DA_CONV: {mode!r}")
    return mode


def convolution_mode(requested: str | None = None) -> str:
    selected = requested if requested is not None else os.environ.get("DA_CONV")
    if selected is not None:
        return _validate_convolution_mode(selected)
    if os.name == "nt" and not ctypes.windll.kernel32.IsProcessorFeaturePresent(41):  # PF_AVX512F
        return "direct"
    return "auto"


@contextmanager
def depth_convolution(mode: str):
    _validate_convolution_mode(mode)
    previous = os.environ.get("DA_CONV")
    os.environ["DA_CONV"] = mode
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("DA_CONV", None)
        else:
            os.environ["DA_CONV"] = previous


class DepthEngine:
    def __init__(self, library_path: Path, model_path: Path, runtime_dir: Path | None = None, threads: int = 2):
        if not isinstance(threads, int) or isinstance(threads, bool) or threads < 1:
            raise ValueError("threads must be a positive integer")
        with ExitStack() as resources:
            if os.name == "nt":
                runtime_dirs = [library_path.parent]
                if runtime_dir is not None:
                    runtime_dirs.append(runtime_dir)
                for directory in runtime_dirs:
                    if directory.exists():
                        directory_handle = os.add_dll_directory(str(directory.resolve()))
                        resources.callback(directory_handle.close)
            self.lib = ctypes.CDLL(str(library_path.resolve()))
            required = ("da_capi_load", "da_capi_free", "da_capi_free_floats",
                        "da_capi_last_error", "da_capi_depth_dense")
            missing = [name for name in required if not hasattr(self.lib, name)]
            if missing:
                raise RuntimeError("DA3 shared library is missing the reconstruction C API: "
                                   + ", ".join(missing) + "; rebuild the native adapter")
            self.lib.da_capi_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
            self.lib.da_capi_load.restype = ctypes.c_void_p
            self.lib.da_capi_free.argtypes = [ctypes.c_void_p]
            self.lib.da_capi_free.restype = None
            self.lib.da_capi_free_floats.argtypes = [ctypes.c_void_p]
            self.lib.da_capi_free_floats.restype = None
            self.lib.da_capi_last_error.argtypes = [ctypes.c_void_p]
            self.lib.da_capi_last_error.restype = ctypes.c_char_p
            self.lib.da_capi_depth_dense.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_int),
            ]
            self.lib.da_capi_depth_dense.restype = ctypes.c_int
            self.ctx = self.lib.da_capi_load(os.fsencode(model_path.resolve()), threads)
            if not self.ctx:
                raise RuntimeError(f"DA3 could not load model: {model_path}")
            resources.callback(self.lib.da_capi_free, self.ctx)
            self._resources = resources.pop_all()

    def predict(self, image_path: Path, *, include_pose: bool = True) -> dict:
        if self.ctx is None:
            raise RuntimeError("DepthEngine is closed")
        height = ctypes.c_int()
        width = ctypes.c_int()
        depth_ptr = ctypes.c_void_p()
        conf_ptr = ctypes.c_void_p()
        sky_ptr = ctypes.c_void_p()
        extrinsics = (ctypes.c_float * 12)() if include_pose else None
        intrinsics = (ctypes.c_float * 9)() if include_pose else None
        is_metric = ctypes.c_int()
        try:
            status = self.lib.da_capi_depth_dense(
                self.ctx,
                os.fsencode(image_path.resolve()),
                ctypes.byref(height),
                ctypes.byref(width),
                ctypes.byref(depth_ptr),
                ctypes.byref(conf_ptr),
                ctypes.byref(sky_ptr),
                extrinsics,
                intrinsics,
                ctypes.byref(is_metric),
            )
            if status != 0:
                detail = self.lib.da_capi_last_error(self.ctx)
                message = detail.decode("utf-8", errors="replace") if detail else "unknown DA3 error"
                raise RuntimeError(f"DA3 inference failed for {image_path.name}: {message}")
            if height.value <= 0 or width.value <= 0:
                raise RuntimeError(f"DA3 returned invalid depth dimensions: {height.value} x {width.value}")
            if not depth_ptr or not conf_ptr:
                raise RuntimeError("the selected DA3 checkpoint did not return depth and confidence")
            count = height.value * width.value
            depth = np.ctypeslib.as_array(ctypes.cast(depth_ptr, ctypes.POINTER(ctypes.c_float)), shape=(count,)).copy()
            confidence = np.ctypeslib.as_array(ctypes.cast(conf_ptr, ctypes.POINTER(ctypes.c_float)), shape=(count,)).copy()
            return {
                "depth": depth.reshape(height.value, width.value),
                "confidence": confidence.reshape(height.value, width.value),
                "extrinsics": np.ctypeslib.as_array(extrinsics).reshape(3, 4).copy() if include_pose else None,
                "intrinsics": np.ctypeslib.as_array(intrinsics).reshape(3, 3).copy() if include_pose else None,
                "is_metric": bool(is_metric.value),
            }
        finally:
            # ExitStack still attempts every release if one of the frees raises.
            with ExitStack() as buffers:
                for pointer in (sky_ptr, conf_ptr, depth_ptr):
                    if pointer:
                        buffers.callback(self.lib.da_capi_free_floats, pointer)

    def close(self) -> None:
        try:
            self._resources.close()
        finally:
            self.ctx = None

    def __enter__(self) -> "DepthEngine":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
