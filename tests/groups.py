"""Lightweight execution groups for unittest discovery."""


def transport(case):
    case.transport_required = True
    return case


def gpu(case):
    case.gpu_required = True
    return case
