"""Optional GPU backend: CuPy drop-ins for the large-array NumPy/SciPy work
of the 4 m stages, with automatic CPU fallback.

``np`` and ``nd`` are the active backend's ``numpy`` and ``scipy.ndimage``
(``numpy``/``scipy`` on the CPU, ``cupy``/``cupyx.scipy.ndimage`` on the GPU);
``dev()`` moves an array to the backend, ``host()`` back to NumPy. Use them
through the module (``xp.np.where``, ``xp.nd.label``), since ``init()`` and
``cpu()`` switch them.

- ``init()`` picks the GPU if CuPy imports and a CUDA device runs a test
  kernel, unless ``TF3_GPU=0`` or ``--cpu`` asks for the CPU. ``prewarm()``
  creates the CUDA context in the background while coarse stages run.
- GPU stages take and return host arrays, decorated with ``@xp.stage``:
  device memory is released after each, and an out-of-memory stage is redone
  on the CPU. Stages must not draw random numbers (a redo would change them).
- Coarse fields (fewer than ``GPU_MIN`` cells) stay on the CPU (``big()``),
  so coarse evolution is bit-identical on either backend.
"""
from __future__ import annotations

import contextlib
import ctypes
import functools
import os
import threading
import warnings
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import numpy
import scipy.fft
import scipy.ndimage

from .common import log

_F = TypeVar("_F", bound=Callable[..., Any])

np: Any = numpy               # active backend: numpy or cupy ...
nd: Any = scipy.ndimage       # ... and scipy.ndimage or cupyx.scipy.ndimage
GPU: bool = False
GPU_MIN: int = 2_000_000      # cells; smaller fields stay on the CPU (all coarse-grid fields)
_cp: Any = None
_warm: threading.Thread | None = None


def backend_name() -> str:
    """Return ``"GPU"`` when CUDA is active, else ``"CPU"``."""
    return "GPU" if GPU else "CPU"


def is_device_array(a: Any) -> bool:
    """Return True if *a* is a CuPy device array."""
    return _cp is not None and isinstance(a, _cp.ndarray)


def array_module(a: Any) -> Any:
    """Return the array module (``cupy`` or ``numpy``) owning *a*."""
    return _cp if is_device_array(a) else numpy


def _disabled(cpu_flag: bool) -> bool:
    return cpu_flag or os.environ.get("TF3_GPU", "1").strip().lower() in ("0", "no", "false", "off", "cpu")


def _warm_context() -> None:
    try:
        lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        dev_id, ctx = ctypes.c_int(), ctypes.c_void_p()
        if lib.cuInit(0) == 0 and lib.cuDeviceGet(ctypes.byref(dev_id), 0) == 0:
            lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev_id)
    except Exception:
        pass                                    # init() reports what is wrong


def prewarm(cpu_flag: bool = False) -> None:
    """Start creating the CUDA context in the background (2-3 s on a laptop
    GPU). ctypes releases the GIL, so this overlaps the coarse stages; the
    CUDA runtime that CuPy uses later picks up the same primary context."""
    global _warm
    if _warm is None and not _disabled(cpu_flag):
        _warm = threading.Thread(target=_warm_context, daemon=True)
        _warm.start()


def init(cpu_flag: bool = False) -> str:
    """Select the backend and return a one-line description for the log."""
    global np, nd, GPU, _cp
    np, nd, GPU = numpy, scipy.ndimage, False
    if _disabled(cpu_flag):
        return "CPU (GPU disabled)"
    if _warm is not None:
        _warm.join()
    try:
        with warnings.catch_warnings():
            # the pip CUDA wheels need no CUDA_PATH; CuPy warns anyway
            warnings.simplefilter("ignore")
            import cupy
            import cupyx.scipy.ndimage
        x = cupy.arange(16, dtype=cupy.float64)
        float((x * x).sum())                     # device, driver and NVRTC all work
        name = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)["name"]
        free_mb = cupy.cuda.runtime.memGetInfo()[0] / 2 ** 20
    except Exception as exc:                     # no CuPy, no device, driver too old ...
        msg = str(exc).strip().splitlines()[0][:120] if str(exc).strip() else ""
        return f"CPU (no usable GPU: {type(exc).__name__} {msg})"
    # no FFT plan cache: plans for the 4097/3585 sizes (Bluestein) hold
    # ~0.3-0.7 GB of work area each, and a run makes only four FFTs
    cupy.fft.config.get_plan_cache().set_size(0)
    _cp = cupy
    np, nd, GPU = cupy, cupyx.scipy.ndimage, True
    name = name.decode() if isinstance(name, bytes) else name
    return f"GPU ({name}, CuPy {cupy.__version__}, {free_mb:.0f} MB free)"


@contextlib.contextmanager
def cpu(on: bool = True) -> Iterator[None]:
    """Within the block, use the CPU backend (if *on*)."""
    global np, nd, GPU
    saved = np, nd, GPU
    if on:
        np, nd, GPU = numpy, scipy.ndimage, False
    try:
        yield
    finally:
        np, nd, GPU = saved


def big(a: Any) -> bool:
    """True if *a* (an array or shape tuple) should go to the GPU."""
    size = a.size if hasattr(a, "size") else int(numpy.prod(a))
    return GPU and size >= GPU_MIN


def dev(a: Any) -> Any:
    """Move *a* to the active backend (no-op on CPU or for device arrays)."""
    return _cp.asarray(a) if GPU else numpy.asarray(a)


def host(a: Any) -> Any:
    """Move *a* to a NumPy array (NumPy arrays and scalars pass through)."""
    return _cp.asnumpy(a) if is_device_array(a) else a


def free() -> None:
    """Return pooled device memory to the driver."""
    if _cp is not None:
        _cp.get_default_memory_pool().free_all_blocks()
        _cp.get_default_pinned_memory_pool().free_all_blocks()


def _out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):            # incl. cupy's OutOfMemoryError
        return True
    s = str(exc).upper()
    return isinstance(exc, RuntimeError) and ("MEMORY" in s or "ALLOC" in s)


def stage(fn: _F) -> _F:
    """Decorator for a GPU stage (host arrays in and out). Frees device
    memory afterwards; on out-of-memory, redoes the stage on the CPU."""
    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        if not GPU:
            return fn(*args, **kwargs)
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if not _out_of_memory(exc):
                raise
            log(f"  GPU out of memory in {fn.__name__} ({type(exc).__name__}); redoing it on the CPU")
        finally:
            free()
        with cpu():
            return fn(*args, **kwargs)
    return run  # type: ignore[return-value]


# ---- drop-ins: take numpy or backend arrays, return backend arrays

def edt(mask: Any, return_indices: bool = False, sampling: Any = None) -> Any:
    """Euclidean distance (float64) from each nonzero cell of *mask* to the
    nearest zero cell, optionally with that cell's indices ``(2, ny, nx)``."""
    return nd.distance_transform_edt(dev(mask), sampling=sampling, return_indices=return_indices)


def gaussian_filter(a: Any, sigma: Any, **kw: Any) -> Any:
    return nd.gaussian_filter(dev(a), sigma, **kw)


def map_coordinates(a: Any, coords: Any, order: int = 3, mode: str = "nearest", prefilter: bool = True) -> Any:
    """Spline interpolation of *a* at *coords* ``(2, ...)``. cupyx matches scipy,
    spline prefilter included, to ~1e-14 for every mode and order 1-5."""
    return nd.map_coordinates(dev(a), dev(coords), order=order, mode=mode, prefilter=prefilter)


def label(mask: Any, conn8: bool = True) -> tuple[Any, int]:
    """Connected components (8-connected by default): ``(labels, count)``."""
    s = numpy.ones((3, 3), bool) if conn8 else None
    return nd.label(dev(mask), structure=None if s is None else dev(s))


def label_sizes(lab: Any, n: int) -> Any:
    """Cell count of labels ``1..n`` (exact ints)."""
    return np.bincount(dev(lab).ravel(), minlength=n + 1)[1:]


def rfft2(a: Any) -> Any:
    return np.fft.rfft2(dev(a)) if GPU else scipy.fft.rfft2(a, workers=-1)


def irfft2(F: Any, s: tuple[int, int]) -> Any:
    return np.fft.irfft2(dev(F), s=s) if GPU else scipy.fft.irfft2(F, s=s, workers=-1)
