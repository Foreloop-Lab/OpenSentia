"""Check a concrete camera layout before allocating capture buffers."""

import math
import os

from ..errors import require


def _available_ram():
    if os.name == "nt":
        import ctypes as ct

        class Memory(ct.Structure):
            _fields_ = [
                ("length", ct.c_uint32),
                ("load", ct.c_uint32),
                ("total", ct.c_uint64),
                ("available", ct.c_uint64),
                ("other", ct.c_uint64 * 5),
            ]

        state = Memory(length=ct.sizeof(Memory))
        if ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(state)):
            return state.available
    else:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except (OSError, ValueError, AttributeError):
            pass
    return None


def frame_resources(cfg, size, eyes, worlds, *, diagnostic, integrated, buffered=1, glass=False):
    """Report per-capture costs. A device ceiling is not a free-memory guarantee."""
    w, h = size
    layers = eyes * worlds
    pixels = w * h * layers
    spp = cfg["sampling"]["spp"]
    backend = cfg["backend"]
    info = dict(
        backend=backend,
        size_px=[w, h],
        eyes=eyes,
        worlds=worlds,
        spp=spp,
        rgb_bytes=3 * pixels,
        buffered_rgb_bytes=3 * pixels * buffered,
    )

    def fits(name, requested, limit, remedy):
        require(
            limit is None or requested <= limit,
            "size_px",
            remedy,
            "FRAME_LIMIT",
            **info,
            resource=name,
            requested=requested,
            limit=limit,
        )

    if backend != "wgpu":
        if backend == "mitsuba":
            tile = cfg["transport"]["tile_px"] or max(size)
            fits(
                "tile_samples",
                min(w, tile) * min(h, tile) * spp,
                2**32 - 1,
                "Reduce transport.tile_px or the samples per pixel.",
            )
        # Full image and first-hit data, plus one eye's vectorized rays and work arrays.
        info["host_image_bytes"] = pixels * 60 + w * h * 96
        fits(
            "host_image_bytes",
            info["host_image_bytes"] + info["buffered_rgb_bytes"],
            _available_ram(),
            "Free host memory or request smaller sensor images.",
        )
        return info

    from ..devices import context, raster_layout

    gpu = context()
    side, layers_limit, storage, buffer = gpu.image_limits()
    scale = math.isqrt(spp)
    aux = pixels * (20 if integrated else 8 if diagnostic else 0)
    shadow = cfg["raster"]["shadow_resolution"] if cfg["shadows"] != "off" else 1
    # Two RGBA16F targets, RG32F IDs, Depth32F, optional refraction and shadow maps.
    textures = pixels * spp * (36 if glass else 28) + 8 * shadow**2
    info.update(
        target_size_px=[w * scale, h * scale],
        texture_layers=layers,
        texture_bytes=textures,
        auxiliary_bytes=aux,
    )
    fits(
        "texture_dimension",
        max(w * scale, h * scale, shadow),
        side,
        "Reduce the side length, samples per pixel or shadow map size.",
    )
    views_per_pass = min(raster_layout().layers, layers_limit) // worlds
    fits(
        "array_layers",
        layers if integrated or "camera" in cfg else worlds,
        min(raster_layout().layers, layers_limit),
        "Use fewer worlds or split an optical group.",
    )
    info.update(views_per_pass=views_per_pass, passes=(eyes + views_per_pass - 1) // views_per_pass)
    for name, size_bytes in (("rgb_buffer_bytes", pixels * 3), ("auxiliary_buffer_bytes", aux)):
        fits(
            name,
            (size_bytes + 3) // 4 * 4,
            min(storage, buffer),
            "Use fewer worlds or smaller sensor images for this buffer.",
        )
    # Excludes meshes, driver overhead, optional histories and external consumer leases.
    required = textures + aux * (2 if integrated else 1) + info["buffered_rgb_bytes"]
    info["device_image_bytes"] = required
    fits(
        "device_image_bytes",
        required,
        gpu.local_heap_bytes,
        "Use fewer worlds, smaller images or fewer raster samples.",
    )
    return info
