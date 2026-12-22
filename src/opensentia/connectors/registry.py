"""Read entry point metadata without importing third-party code."""

from importlib.metadata import entry_points

from ..core.identity import identifier
from ..errors import SentiaError, require
from ..version import check_version
from .connection import API_VERSION, Connector

_GROUP = "opensentia.connectors"


def discover():
    """List installed connector entry points without resolving their targets."""
    return sorted(
        [
            dict(
                name=e.name,
                entry=e.value,
                distribution=d.name if (d := e.dist) else "",
                version=d.version if d else "",
            )
            for e in entry_points(group=_GROUP)
        ],
        key=lambda e: (e["name"], e["distribution"]),
    )


def load(name):
    """Load a connector class explicitly selected by the local host."""
    identifier(name)
    matches = list(entry_points(group=_GROUP, name=name))
    require(
        len(matches) == 1,
        "connector",
        "Install one trusted provider with a unique ID. Run opensentia connectors list.",
        "CONNECTOR_UNAVAILABLE",
        name=name,
        providers=len(matches),
    )
    try:
        cls = matches[0].load()
    except (ImportError, AttributeError) as e:
        raise SentiaError(
            "CONNECTOR_UNAVAILABLE",
            "connector",
            "Check the connector installation and its optional dependencies.",
            name=name,
            reason=str(e),
        ) from e
    require(
        isinstance(cls, type)
        and issubclass(cls, Connector)
        and cls.id == name
        and isinstance(cls.version, str)
        and cls.version
        and cls.send != Connector.send,
        "connector",
        "Choose a compatible Connector class with a matching id and API.",
        "CONNECTOR_INVALID",
        name=name,
        api=API_VERSION,
    )
    check_version(cls.api, API_VERSION, "connector.api", "CONNECTOR_INVALID")
    return cls
