"""Metadata-only discovery. Import only a host-selected, trusted entry point."""

from importlib.metadata import EntryPoint, entry_points

from ..errors import SentiaError, require
from ..storage import read
from ..version import check_version
from .api import API_VERSION, check, descriptor, plugin_id

GROUP = "opensentia.plugins"


def discover(manifest=None):
    """Return installed entry points and optional local manifest metadata without loading providers."""
    rows = []
    for ep in entry_points(group=GROUP):
        rows.append(
            dict(
                id=ep.name,
                entry=ep.value,
                distribution=ep.dist.name,
                distribution_version=ep.dist.version,
            )
        )
    if manifest:
        doc = read(manifest)
        check(isinstance(doc, dict), "Use a manifest mapping.")
        check_version(doc.get("api"), API_VERSION, "manifest.api", "PLUGIN_INVALID")
        check(isinstance(doc.get("plugins"), list), "Use a static plugins list.")
        for item in doc["plugins"]:
            check(
                isinstance(item, dict)
                and isinstance(item.get("entry"), str)
                and ":" in item["entry"]
                and (
                    "version" not in item or (isinstance(item["version"], str) and item["version"])
                )
                and set(item) <= {"id", "version", "entry", "requires", "implementation_sha256"},
                "Specify a plugin id and a package.module:object entry.",
            )
            plugin_id(item.get("id"))
            rows.append(dict(item, api=API_VERSION, distribution="manifest"))
    return sorted(rows, key=lambda r: r["id"])


def info(name, manifest=None):
    """Return metadata for one unambiguous plugin ID without executing its implementation."""
    matches = [x for x in discover(manifest) if x["id"] == plugin_id(name)]
    require(
        matches,
        "plugin",
        "Install your optional package separately or supply its trusted manifest.",
        "PLUGIN_MISSING",
        plugin=name,
    )
    require(
        len(matches) == 1,
        "plugin",
        "Resolve duplicate plugin IDs in the selected environment.",
        "PLUGIN_CONFLICT",
        plugin=name,
    )
    return matches[0]


def load(name, manifest=None):
    """Explicit host opt-in. The loaded Python package has normal process privileges."""
    row = info(name, manifest)
    try:
        entry = EntryPoint(name=name, value=row["entry"], group=GROUP).load()
        check(getattr(entry, "id", None) == name, "Match the selected identifier.")
        check_version(getattr(entry, "api", None), API_VERSION, "plugin.api", "PLUGIN_INVALID")
        check(isinstance(entry.version, str) and entry.version, "Declare a plugin version string.")
        if "version" in row:
            check_version(entry.version, row["version"], "plugin.version", "PLUGIN_INVALID")
        if "implementation_sha256" in row:
            check(
                descriptor(entry)["implementation_sha256"] == row["implementation_sha256"],
                "Use the implementation named by the static manifest.",
            )
        return entry
    except SentiaError:
        raise
    except Exception as exc:
        raise SentiaError(
            "PLUGIN_LOAD",
            "plugin",
            "Check the trusted package, entry point and dependencies.",
            plugin=name,
            reason=str(exc),
        ) from exc
