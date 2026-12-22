"""Device selection and independently owned sensor outputs. No implicit host array conversion."""

import ctypes as ct
import os
import sys
from functools import lru_cache
from importlib import import_module
from math import prod
from threading import local
from typing import NamedTuple
from weakref import finalize

import numpy as np

from .errors import SentiaError, require
from .version import native_module

_state = local()


def context():
    if not hasattr(_state, "gpu"):
        try:
            _state.gpu = native_module().Context()
        except (ImportError, RuntimeError, OSError) as exc:
            raise SentiaError(
                "GPU_UNAVAILABLE",
                "device",
                "Install a native wheel and a hardware driver.",
                reason=str(exc),
            ) from exc
    return _state.gpu


def describe():
    c = context()
    return dict(
        backend=c.backend,
        adapter=c.name,
        driver=c.driver,
        multiview=c.multiview,
        external_memory=c.external,
        uuid=bytes(c.uuid).hex(),
        implementation="wgpu 27",
        window=False,
    )


def device_info():
    try:
        device = context()
        side, layers, storage, buffer = device.image_limits()
        return dict(
            available=True,
            **describe(),
            image_limits=dict(
                texture_dimension=side,
                array_layers=layers,
                storage_bytes=storage,
                buffer_bytes=buffer,
                local_heap_bytes=device.local_heap_bytes,
            ),
        )
    except SentiaError as e:
        return dict(available=False, reason=e.details)


def host(value):
    return value.numpy() if isinstance(value, DeviceArray) else value


class _External(ct.Structure):
    _fields_ = [
        ("kind", ct.c_int),
        ("handle", ct.c_void_p),
        ("name", ct.c_void_p),
        ("size", ct.c_uint64),
        ("flags", ct.c_uint),
        ("reserved", ct.c_uint * 16),
    ]


class _Region(ct.Structure):
    _fields_ = [
        ("offset", ct.c_uint64),
        ("size", ct.c_uint64),
        ("flags", ct.c_uint),
        ("reserved", ct.c_uint * 16),
    ]


def _ok(status):
    require(
        status == 0,
        "cuda",
        "Check Vulkan and CUDA device interoperability.",
        "CUDA_INTEROP",
        status=status,
    )


@lru_cache(maxsize=1)
def cuda():
    require(
        sys.platform in ("win32", "linux") and context().external,
        "cuda",
        "Choose a Vulkan device with exportable storage buffers on Windows or Linux.",
        "CUDA_INTEROP",
    )
    try:
        wp = import_module("warp")
        if sys.platform == "win32":
            driver = ct.WinDLL("nvcuda.dll")
        else:
            driver = ct.CDLL("libcuda.so.1")
    except (ImportError, OSError) as e:
        raise SentiaError("GPU_UNAVAILABLE", "cuda", "Install the batch extra and driver.") from e
    wp.config.log_level = wp.LOG_WARNING
    try:
        wp.init()
        devices = wp.get_cuda_devices()
    except (RuntimeError, OSError) as e:
        raise SentiaError(
            "GPU_UNAVAILABLE", "cuda", "Check CUDA driver and device access.", reason=str(e)
        ) from e
    for gpu in devices:
        uuid = (ct.c_ubyte * 16)()
        _ok(driver.cuDeviceGetUuid(ct.byref(uuid), ct.c_int(gpu.ordinal)))
        if bytes(uuid) == bytes(context().uuid):
            return wp, gpu, driver
    raise SentiaError("CUDA_INTEROP", "cuda", "Select matching Vulkan and CUDA devices.")


def _import_memory(raw, driver, external):
    """Import a dedicated Vulkan allocation. Only successful FD imports transfer ownership."""
    kind = 2 if sys.platform == "win32" else 1
    handle = raw.export()
    imported = False
    try:
        # On x86-64 the fd occupies the first four bytes of the zero-filled handle union.
        desc = _External(kind, handle, None, raw.allocation, 1)
        _ok(driver.cuImportExternalMemory(ct.byref(external), ct.byref(desc)))
        imported = True
    finally:
        if sys.platform == "win32":
            ct.windll.kernel32.CloseHandle(ct.c_void_p(handle))
        elif not imported:
            os.close(handle)


class _Allocation:
    """Keep the Vulkan allocation alive through the last CUDA or DLPack view."""

    def __init__(self, raw):
        self.raw = raw
        self.ptr = None

    def map(self):
        if self.ptr is not None:
            return self.ptr
        wp, gpu, drv = cuda()
        ptr = ct.c_uint64()
        ext = ct.c_void_p()
        with wp.ScopedDevice(gpu):
            _import_memory(self.raw, drv, ext)
            try:
                region = _Region(0, self.raw.size, 0)
                _ok(drv.cuExternalMemoryGetMappedBuffer(ct.byref(ptr), ext, ct.byref(region)))
            except BaseException:
                drv.cuDestroyExternalMemory(ext)
                raise
        self.cuda_refs = (wp, gpu, drv, ext)
        self.ptr = ptr.value
        return self.ptr

    def __del__(self):
        if (ptr := getattr(self, "ptr", None)) and not sys.is_finalizing():
            wp, gpu, drv, ext = self.cuda_refs
            with wp.ScopedDevice(gpu):
                drv.cuMemFree_v2(ct.c_uint64(ptr))
                drv.cuDestroyExternalMemory(ext)


def _recycle(cache, key, owner):
    if len(cache) >= 12 and key not in cache:
        cache.pop(next(iter(cache)))
    items = cache.setdefault(key, [])
    if len(items) < 3:
        items.append(owner)


class RasterLayout(NamedTuple):
    seed_base: int
    camera_base: int
    camera_columns: int
    worlds: int
    layers: int
    vector_bytes: int


@lru_cache(maxsize=1)
def raster_layout() -> RasterLayout:
    context()
    layout = RasterLayout(*native_module().RASTER_LAYOUT)
    require(
        layout.vector_bytes == 4 * np.dtype("f4").itemsize
        and layout.camera_columns == 4
        and (layout.camera_base - layout.seed_base) * 4 >= layout.worlds,
        "layout",
        "Rebuild the native module for the current raster layout.",
        "LAYOUT_MISMATCH",
    )
    return layout


class DeviceArray:
    """Dense device tensor. Host access is explicit, and a live lease prevents pool reuse."""

    def __init__(self, shape, dtype=np.uint8, *, shared=False):
        self.shape = tuple(shape)
        self.ndim = len(shape)
        self.dtype = np.dtype(dtype)
        require(
            self.ndim > 0
            and all(isinstance(n, (int, np.integer)) and n > 0 for n in self.shape)
            and (self.dtype in (np.uint8, np.float32) or (not shared and self.dtype == np.uint32)),
            "shape",
            "Use positive dimensions and uint8 or float32.",
        )
        self.nbytes = int(np.prod(self.shape, dtype=object)) * self.dtype.itemsize
        self.shared = shared
        key = (self.nbytes, shared)
        if not hasattr(_state, "pool"):
            _state.pool = {}
        if shared:
            cuda()
        available = _state.pool.get(key)
        self._owner = (
            available.pop() if available else _Allocation(context().buffer(self.nbytes, shared))
        )
        # Hold the mapping outside any unreachable Session cycle. A __del__ on the
        # lease could otherwise return a simultaneously finalized CUDA owner to the pool.
        # weakref.finalize.atexit is a writable property despite the empty slots.
        release = finalize(self, _recycle, _state.pool, key, self._owner)
        release.atexit = False  # type: ignore[misc]

    def reshape(self, shape):
        """Shape-only view retaining the original allocation lease."""
        require(
            all(n > 0 for n in shape)
            and int(np.prod(shape, dtype=object)) * self.dtype.itemsize == self.nbytes,
            "shape",
            "Preserve the full allocation.",
        )
        return self._view(type(self), tuple(shape))

    def _view(self, cls, shape):
        view = object.__new__(cls)
        view.__dict__.update(self.__dict__, _parent=self, shape=shape, ndim=len(shape))
        return view

    def readonly(self, *, independent: bool = False) -> "DeviceArray":
        """Share the allocation lease without exposing a writeable buffer."""
        if isinstance(self, _ReadOnlyArray) and not independent:
            return self
        return self._view(_ReadOnlyArray, self.shape)

    def copy(self) -> "DeviceArray":
        """Return an independent writable copy on the same device."""
        return concatenate([self])

    def __len__(self):
        return self.shape[0]

    @property
    def _raw(self):
        return self._owner.raw

    @property
    def buffer(self):
        """Native buffer handle for writable allocations. Delivered read-only views reject access."""
        return self._raw

    def write(self, values):
        """Upload host values of matching shape and dtype in place. Delivered views reject writes."""
        a = np.ascontiguousarray(values)
        require(
            a.shape == self.shape and a.dtype == self.dtype,
            "buffer",
            "Use a matching upload layout.",
        )
        self._raw.upload(a.tobytes())

    def numpy(self) -> np.ndarray:
        """Read back all bytes to a host NumPy array with the same shape and dtype."""
        return np.frombuffer(self._raw.read(), dtype=self.dtype).reshape(self.shape)

    def read_row(self, index):
        """Copy one delivered row without exporting other samples or worlds."""
        require(
            type(index) is int and -len(self) <= index < len(self),
            "index",
            "Choose an available device row.",
        )
        index %= len(self)
        size = self.nbytes // len(self)
        data = self._raw.read(index * size, size)
        return np.frombuffer(data, dtype=self.dtype).reshape(self.shape[1:])

    def tobytes(self):
        """Read the entire contiguous allocation back to host bytes."""
        return self._raw.read()

    def warp_view(self):
        """Return a flat Warp view of a writable CUDA-shared allocation, retaining its owner.

        Requires the batch dependencies and shared Vulkan/CUDA memory. Read-only
        deliveries reject this writable view. A consumer must finish device work
        before dropping the view.
        """
        require(
            self.shared, "output", "Select dlpack for a CUDA-shared allocation.", "CUDA_INTEROP"
        )
        wp, gpu, _ = cuda()
        dtype = {np.dtype("uint8"): wp.uint8, np.dtype("float32"): wp.float32}[self.dtype]
        # Warp currently limits ordinary arrays to four dimensions.
        a = wp.array(
            ptr=self._owner.map(),
            shape=(self.nbytes // self.dtype.itemsize,),
            dtype=dtype,
            device=gpu,
        )
        a._allocation_owner = self
        return a

    def __dlpack_device__(self):
        """Return the CUDA device kind and ordinal for a shared array. Other buffers raise CUDA_INTEROP."""
        require(self.shared, "output", "Select dlpack for CUDA tensor interchange.", "CUDA_INTEROP")
        return 2, cuda()[1].ordinal

    def __dlpack__(self, stream=None, *, copy=None, dl_device=None, max_version=None):
        """Lease the full shared allocation to a same-device consumer without host transfer or copying."""
        return self._export(self.shape, 0, copy, dl_device)

    def export_row(self, index, *, views=None, copy=None, dl_device=None):
        """Export an ordered contiguous slab with a lease on its parent device buffer."""
        require(
            type(index) is int and 0 <= index < len(self), "index", "Select a valid device row."
        )
        shape = self.shape[1:]
        offset = index * (self.nbytes // len(self))
        if views is not None:
            if not views or tuple(views) != tuple(range(views[0], views[0] + len(views))):
                raise BufferError("Select contiguous ordered views or copy the row explicitly.")
            require(
                len(shape) == 4 and 0 <= views[0] and views[-1] < shape[0],
                "views",
                "Select existing views.",
            )
            offset += views[0] * prod(shape[1:]) * self.dtype.itemsize
            shape = (len(views), *shape[1:])
        return self._export(shape, offset, copy, dl_device)

    def _export(self, shape, offset, copy, dl_device):
        device = self.__dlpack_device__()
        if copy or (dl_device is not None and dl_device != device):
            raise BufferError("Only same-device, shared export is available.")
        require(
            self._raw.size == self.nbytes == prod(self.shape) * self.dtype.itemsize
            and all(n > 0 for n in shape)
            and 0 <= offset
            and offset + prod(shape) * self.dtype.itemsize <= self.nbytes,
            "shape",
            "Export a bounded contiguous range of the source allocation.",
        )
        # Producers complete shared writes before delivery. Retain the pool lease
        # through the last capsule. Consumers own asynchronous stream completion.
        return native_module().capsule(
            self, self._owner.map() + offset, shape, device[1], self.dtype == np.float32
        )


class _ReadOnlyArray(DeviceArray):
    """Immutable delivery view. External DLPack consumers must respect the lease."""

    def __setattr__(self, name, value):
        raise AttributeError("Delivered device metadata is read-only.")

    def __delattr__(self, name):
        raise AttributeError("Delivered device metadata is read-only.")

    def _deny(self):
        raise SentiaError("READ_ONLY", "buffer", "Call copy() for a writable device allocation.")

    def write(self, values):
        self._deny()

    def warp_view(self):
        self._deny()

    @property
    def buffer(self):
        self._deny()


def upload(array, shared=False):
    a = np.ascontiguousarray(array)
    b = DeviceArray(a.shape, a.dtype, shared=shared)
    b._raw.upload(a.tobytes())
    return b


def dispatch(source, entry, arrays, groups):
    if not hasattr(_state, "kernels"):
        _state.kernels = {}
    key = (source, entry)
    if key not in _state.kernels:
        _state.kernels[key] = native_module().Kernel(context(), source, entry)
    _state.kernels[key].run([a._raw for a in arrays], groups)


_COPY = """
@group(0) @binding(0) var<storage,read> src:array<u32>;
@group(0) @binding(1) var<storage,read_write> dst:array<u32>;
@group(0) @binding(2) var<storage,read> limits:array<u32>;
@compute @workgroup_size(128)
fn copy_data(@builtin(global_invocation_id) gid:vec3u) {
    let word=limits[0]/4u+gid.x+gid.y*131072u;
    let start=word*4u;
    if start>=limits[0]+limits[1] {return;}
    if limits[0]%4u==0u && start+4u<=limits[0]+limits[1] {
        dst[word]=src[(start-limits[0])/4u];return;
    }
    var v=dst[word];
    for(var k=0u;k<4u;k++){
        let j=start+k-limits[0];
        if j<limits[1] {
            let code=(src[j/4u]>>((j%4u)*8u))&255u;
            v=(v&~(255u<<(k*8u)))|(code<<(k*8u));
        }
    }
    dst[word]=v;
}
"""


def concatenate(arrays):
    first = arrays[0]
    out = DeviceArray((sum(map(len, arrays)), *first.shape[1:]), first.dtype, shared=first.shared)
    if all(
        a.nbytes % 4 == 0 and a.shape[1:] == first.shape[1:] and a.dtype == first.dtype
        for a in arrays
    ):
        context().join([a._raw for a in arrays], out._raw)
        return out
    offset = 0
    for value in arrays:
        require(
            value.shape[1:] == first.shape[1:] and value.dtype == first.dtype,
            "streams",
            "Use matching arrays.",
        )
        args = upload(np.asarray([offset, value.nbytes], "u4"))
        groups = (value.nbytes + offset % 4 + 511) // 512
        dispatch(
            _COPY, "copy_data", [value, out, args], (min(1024, groups), (groups + 1023) // 1024, 1)
        )
        offset += value.nbytes
    return out


_PICK = """
@group(0) @binding(0) var<storage,read> source:array<u32>;
@group(0) @binding(1) var<storage,read> info:array<u32>;
@group(0) @binding(2) var<storage,read_write> output:array<u32>;
@compute @workgroup_size(128)
fn select_rows(@builtin(global_invocation_id) id:vec3u){
    let word=id.x+id.y*131072u;
    if word*4u>=info[1]{return;}
    var v=0u;
    for(var k=0u;k<4u;k++){
        let i=4u*word+k;
        if i<info[1]{
            let j=info[2u+i/info[0]]*info[0]+i%info[0];
            v|=((source[j/4u]>>((j%4u)*8u))&255u)<<(k*8u);
        }
    }
    output[word]=v;
}
"""


def pick(array, rows):
    require(
        len(rows) > 0 and all(type(i) is int and 0 <= i < len(array) for i in rows),
        "rows",
        "Choose available rows.",
    )
    if not isinstance(array, DeviceArray):
        return array[rows]
    out = DeviceArray((len(rows), *array.shape[1:]), array.dtype, shared=array.shared)
    args = upload(np.asarray([array.nbytes // len(array), out.nbytes, *rows], "u4"))
    groups = (out.nbytes + 511) // 512
    dispatch(
        _PICK, "select_rows", [array, args, out], (min(1024, groups), (groups + 1023) // 1024, 1)
    )
    return out
