"""Portable snapshots and independent in-memory array copies."""

from base64 import b64decode, b64encode
from math import prod

import numpy as np

from ..devices import DeviceArray, concatenate, upload
from ..errors import SentiaError, require
from ..storage import canonical, decode, sha
from ..version import check_version


def seal(data):
    return decode(canonical(dict(data, sha256=sha(canonical(data)))))


def checked(snapshot, schema):
    require(
        isinstance(snapshot, dict), "snapshot", "Supply a snapshot mapping.", "SNAPSHOT_MISMATCH"
    )
    check_version(snapshot.get("schema"), schema, "snapshot.schema", "SNAPSHOT_MISMATCH")
    data = {k: v for k, v in snapshot.items() if k != "sha256"}
    payload = canonical(data)
    require(
        sha(payload) == snapshot.get("sha256"),
        "snapshot",
        "Use an intact snapshot of this environment type.",
        "SNAPSHOT_MISMATCH",
    )
    return decode(payload)


def readonly(a, *, independent=False):
    """A bytes owner prevents a consumer from re-enabling writes through a view."""
    if isinstance(a, DeviceArray):
        return a.readonly(independent=independent)
    a = np.asarray(a)
    # Wgpu readback owns immutable bytes already. Never reuse a partial view:
    # its base could otherwise expose a row that has not arrived.
    owner = a
    while isinstance(owner, np.ndarray):
        owner = owner.base
    if isinstance(owner, bytes) and len(owner) == a.nbytes and a.flags.c_contiguous:
        # A NumPy view may expose its parent's mutable shape and dtype via .base.
        return np.ndarray(a.shape, dtype=a.dtype, buffer=owner) if independent else a
    return np.ndarray(a.shape, dtype=a.dtype, buffer=a.tobytes())


def clone_array(array):
    """Keep immutable bytes, allocate independent array metadata and device storage."""
    if isinstance(array, DeviceArray):
        return concatenate([array])
    return readonly(array, independent=True)


def encode_array(array):
    return dict(
        dtype=array.dtype.str,
        device=isinstance(array, DeviceArray),
        shared=getattr(array, "shared", False),
        shape=list(array.shape),
        data=b64encode(array.tobytes()).decode("ascii"),
    )


def decode_array(item):
    if isinstance(item, (np.ndarray, DeviceArray)):
        return item
    try:
        dtype = np.dtype(item["dtype"])
        shape = item["shape"]
        data = b64decode(item["data"], validate=True)
        require(
            dtype.kind in "fiub"
            and dtype.itemsize <= 8
            and isinstance(shape, list)
            and all(type(x) is int and 0 <= x <= 2**63 - 1 for x in shape)
            and len(data) == dtype.itemsize * prod(shape)
            and type(item["device"]) is bool
            and type(item["shared"]) is bool
            and (item["device"] or not item["shared"]),
            "array",
            "Require a matching numeric array payload.",
            "SNAPSHOT_MISMATCH",
        )
        value = np.frombuffer(data, dtype).reshape(shape)
    except (TypeError, KeyError, ValueError, OverflowError) as exc:
        raise SentiaError("SNAPSHOT_MISMATCH", "array", "Check the saved array encoding.") from exc
    return upload(value, item["shared"]) if item["device"] else value
