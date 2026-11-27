"""Public PBISC API. Models are loaded lazily to keep metadata tools lightweight."""

__version__ = "0.1.0"
__all__ = ["PBISCPipeline", "__version__"]


def __getattr__(name: str):
    if name == "PBISCPipeline":
        from pbisc.inference import PBISCPipeline
        return PBISCPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
