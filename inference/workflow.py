"""File handling shared by the two command-line steps in inference/."""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

from huggingface_hub import hf_hub_download

MODEL = "junidude14/PBISC"
MODEL_REVISION = "f9e173a6bf554436fd7932955c3af6987a283041"
BASE_VARIANT = "methods-6k-1x-e16-ema"
RECIPE_K = 1000
COUNTS_PER_CELL = 3869.603120208939


def model_file(filename):
    return Path(hf_hub_download(MODEL, filename, revision=MODEL_REVISION))


@contextmanager
def new_output(destination):
    """Make a complete archive visible in one operation, without replacing another run."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp") as tmp:
        yield tmp
        tmp.flush()
        os.link(tmp.name, destination)
