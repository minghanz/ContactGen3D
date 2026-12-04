"""Minimal no-op replacement for Weights & Biases in the internal feature engine."""


class _Run:
    id = "local"
    config = {}


class Image:
    def __init__(self, data, *args, **kwargs):
        self.data = data


class Video:
    def __init__(self, data, *args, **kwargs):
        self.data = data


class Plotly:
    def __init__(self, data, *args, **kwargs):
        self.data = data


def init(*args, **kwargs):
    return _Run()


def log(*args, **kwargs):
    return None


def finish(*args, **kwargs):
    return None
