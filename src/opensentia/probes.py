"""Optional local checks. A successful transfer does not certify an entire experiment."""

import ctypes as ct
import sys
from importlib.util import find_spec

import numpy as np

from .devices import DeviceArray, cuda
from .errors import SentiaError, require


def _driver():
    drv = ct.WinDLL("nvcuda.dll") if sys.platform == "win32" else ct.CDLL("libcuda.so.1")
    count = ct.c_int()
    status = drv.cuInit(0) or drv.cuDeviceGetCount(ct.byref(count))
    require(
        status == 0 and count.value,
        "cuda",
        "Check NVIDIA driver and compute access.",
        "GPU_UNAVAILABLE",
        status=status,
    )
    return {"devices": count.value}


def _transfer():
    wp, gpu, _ = cuda()
    values = np.arange(16, dtype=np.uint8)
    shared = DeviceArray(values.shape, shared=True)
    shared.write(values)
    with wp.ScopedDevice(gpu):
        lease = wp.from_dlpack(shared)
        require(
            np.array_equal(lease.numpy(), values),
            "cuda",
            "Check Vulkan to CUDA visibility.",
            "CUDA_INTEROP",
        )
        lease.fill_(73)
        wp.synchronize_device(gpu)
        require(
            np.all(shared.numpy() == 73), "cuda", "Check CUDA to Vulkan visibility.", "CUDA_INTEROP"
        )
    return dict(
        ordinal=gpu.ordinal,
        bytes=values.nbytes,
        handle="OPAQUE_WIN32" if sys.platform == "win32" else "OPAQUE_FD",
    )


def _transport(device):
    from .rendering.transport import engine

    return {"variant": engine(device).variant()}


def probe(active: bool) -> dict:
    """Separate package detection from optional device and readback checks."""
    packages = {
        k: find_spec(k) is not None for k in ("mujoco", "mujoco_warp", "warp", "mitsuba", "drjit")
    }
    checks = {}
    for name, call in (
        ("cuda_driver", _driver),
        ("dlpack_roundtrip", _transfer),
        ("mitsuba_cpu", lambda: _transport("cpu")),
        ("mitsuba_gpu", lambda: _transport("gpu")),
    ):
        if not active:
            checks[name] = dict(status="not_probed", remedy="Run opensentia doctor --probe.")
            continue
        try:
            checks[name] = dict(status="passed", **call())
        except SentiaError as exc:
            checks[name] = dict(status="unavailable", reason=exc.details)
        except (RuntimeError, ImportError, OSError, AttributeError, BufferError) as exc:
            checks[name] = dict(status="unavailable", reason=str(exc)[:240])
    return dict(packages=packages, checks=checks)
