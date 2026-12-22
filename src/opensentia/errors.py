"""Actionable environment failures."""


class SentiaError(Exception):
    """Structured failure. Inspect details for code, field, remedy, retriable and witness."""

    def __init__(self, code, field, remedy, *, retry=False, **witness):
        super().__init__(remedy)
        self.details = dict(
            code=code,
            field=field,
            remedy=remedy,
            retriable=retry,
            witness=witness,
            auto_applied=False,
        )


def require(condition, field, remedy, code="INVALID_SPEC", **witness):
    if not condition:
        raise SentiaError(code, field, remedy, **witness)
