"""Optional GPU backend: CuPy drop-ins for the large-array numpy/scipy work
of the 4 m stages, with automatic CPU fallback.

`np` and `nd` are the active backend's numpy and scipy.ndimage (numpy/scipy
on the CPU, cupy/cupyx.scipy.ndimage on the GPU); `dev()` moves an array to
the backend, `host()` back to numpy. Use them through the module
(`xp.np.where`, `xp.nd.label`), since `init()` and `cpu()` switch them.

- `init()` (called by the pipeline before the 4 m stages) picks the GPU if
  CuPy imports and a CUDA device runs a test kernel, unless TF3_GPU=0 or
  --cpu asks for the CPU. Until then, and in tools that never call it,
  everything is CPU. `prewarm()` creates the CUDA context in the background
  while the coarse stages run.
- GPU stages are functions that take and return host arrays, decorated
  with `stage`: device memory is released after each, so parallel runs can
  share one GPU, and a stage that runs out of device memory is redone on
  the CPU. Stages must not draw random numbers (a redo would change them).
- Coarse fields (fewer than GPU_MIN cells) stay on the CPU (`big()`), so
  the coarse evolution is bit-identical with either backend.
- Numba kernels always run on the CPU.

GPU results match the CPU to ~1e-14 relative (gaussian, map_coordinates
incl. the cubic spline prefilter, gradient), exactly for EDT distances and
labels; FFTs of the float32 noise agree to ~1e-6. EDT feature indices may
pick a different one of several equidistant features. Final heights differ
by at most a few cm, at a handful of pixels.
"""
import contextlib
import ctypes
import functools
import os
import threading
import warnings

import numpy
import scipy.fft
import scipy.ndimage

np = numpy               # active backend: numpy or cupy ...
nd = scipy.ndimage       # ... and scipy.ndimage or cupyx.scipy.ndimage
GPU = False
GPU_MIN = 2_000_000      # cells; smaller fields stay on the CPU (all coarse-grid fields)
_cp = _warm = None


def _disabled(cpu):
    return cpu or os.environ.get("TF3_GPU", "1").strip().lower() in ("0", "no", "false", "off", "cpu")


def _warm_context():
    try:
        lib = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        dev, ctx = ctypes.c_int(), ctypes.c_void_p()
        if lib.cuInit(0) == 0 and lib.cuDeviceGet(ctypes.byref(dev), 0) == 0:
            lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev)
    except Exception:
        pass                                    # init() reports what is wrong


def prewarm(cpu=False):
    """Start creating the CUDA context in the background (2-3 s on a laptop
    GPU). ctypes releases the GIL, so this overlaps the coarse stages; the
    CUDA runtime that CuPy uses later picks up the same primary context."""
    global _warm
    if _warm is None and not _disabled(cpu):
        _warm = threading.Thread(target=_warm_context, daemon=True)
        _warm.start()


def init(cpu=False):
    """Select the backend; returns a one-line description for the log."""
    global np, nd, GPU, _cp
    np, nd, GPU = numpy, scipy.ndimage, False
    if _disabled(cpu):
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
    except Exception as e:                      # no CuPy, no device, driver too old ...
        msg = str(e).strip().splitlines()[0][:120] if str(e).strip() else ""
        return f"CPU (no usable GPU: {type(e).__name__} {msg})"
    # no FFT plan cache: plans for the 4097/3585 sizes (Bluestein) hold
    # ~0.3-0.7 GB of work area each, and a run makes only four FFTs
    cupy.fft.config.get_plan_cache().set_size(0)
    _cp = cupy
    np, nd, GPU = cupy, cupyx.scipy.ndimage, True
    name = name.decode() if isinstance(name, bytes) else name
    return f"GPU ({name}, CuPy {cupy.__version__}, {free_mb:.0f} MB free)"


@contextlib.contextmanager
def cpu(on=True):
    """Within the block, use the CPU backend (if `on`)."""
    global np, nd, GPU
    saved = np, nd, GPU
    if on:
        np, nd, GPU = numpy, scipy.ndimage, False
    try:
        yield
    finally:
        np, nd, GPU = saved


def big(a):
    """True if `a` (an array or a shape) should go to the GPU."""
    size = a.size if hasattr(a, "size") else int(numpy.prod(a))
    return GPU and size >= GPU_MIN


def dev(a):
    """To the active backend (a no-op on the CPU or for device arrays)."""
    return _cp.asarray(a) if GPU else numpy.asarray(a)


def host(a):
    """To a numpy array (numpy arrays and scalars pass through)."""
    return _cp.asnumpy(a) if _cp is not None and isinstance(a, _cp.ndarray) else a


def free():
    """Return pooled device memory to the driver."""
    if _cp is not None:
        _cp.get_default_memory_pool().free_all_blocks()
        _cp.get_default_pinned_memory_pool().free_all_blocks()


def _out_of_memory(e):
    if isinstance(e, MemoryError):              # incl. cupy's OutOfMemoryError
        return True
    s = str(e).upper()
    return isinstance(e, RuntimeError) and ("MEMORY" in s or "ALLOC" in s)


def stage(fn):
    """Decorator for a GPU stage (host arrays in and out). Frees device
    memory afterwards; if the device runs out of memory, e.g. because
    several runs share it, the stage is redone on the CPU."""
    @functools.wraps(fn)
    def run(*a, **k):
        if not GPU:
            return fn(*a, **k)
        try:
            return fn(*a, **k)
        except Exception as e:
            if not _out_of_memory(e):
                raise
            from .common import log
            log(f"  GPU out of memory in {fn.__name__} ({type(e).__name__}); redoing it on the CPU")
        finally:
            free()
        with cpu():
            return fn(*a, **k)
    return run


# ---- drop-ins: take numpy or backend arrays, return backend arrays

def edt(mask, return_indices=False, sampling=None):
    """Euclidean distance (float64) from each nonzero cell of `mask` to the
    nearest zero cell, optionally with that cell's indices (2, ny, nx)."""
    return nd.distance_transform_edt(dev(mask), sampling=sampling, return_indices=return_indices)


def gaussian_filter(a, sigma, **kw):
    return nd.gaussian_filter(dev(a), sigma, **kw)


def map_coordinates(a, coords, order=3, mode='nearest', prefilter=True):
    """Spline interpolation of `a` at `coords` (2, ...). cupyx matches scipy,
    spline prefilter included, to ~1e-14 for every mode and order 1-5."""
    return nd.map_coordinates(dev(a), dev(coords), order=order, mode=mode, prefilter=prefilter)


def label(mask, conn8=True):
    """Connected components (8-connected by default): (labels, count)."""
    s = numpy.ones((3, 3), bool) if conn8 else None
    return nd.label(dev(mask), structure=None if s is None else dev(s))


def label_sizes(lab, n):
    """Cell count of labels 1..n (as ndimage.sum(1, lab, 1..n), but exact ints)."""
    return np.bincount(lab.ravel(), minlength=n + 1)[1:]


def rfft2(a):
    return np.fft.rfft2(a) if GPU else scipy.fft.rfft2(a, workers=-1)


def irfft2(F, s):
    return np.fft.irfft2(F, s=s) if GPU else scipy.fft.irfft2(F, s=s, workers=-1)
