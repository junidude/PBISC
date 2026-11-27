"""Download only the public, checksum-pinned inputs used by the requested figure."""

import hashlib
import json
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

STUDY = json.loads((Path(__file__).resolve().parents[1] / "releases/study.json").read_text())
LOCK = STUDY["dataset"]
COMPANION_SHA = "88d415f140235a7b90a7f0cb8b1a7f00f1fa4a3a767221a7286ae68227f53312"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Tables:
    def __init__(self, cache=None):
        self.cache = cache
        self.used = {}
        self.index = pd.read_csv(self.download("asset_index.csv")).set_index("file")

    def download(self, name):
        return Path(
            hf_hub_download(
                LOCK["repo"],
                f"{LOCK['path']}/{name}",
                repo_type="dataset",
                revision=LOCK["revision"],
                token=False,
                cache_dir=self.cache,
            )
        )

    def file(self, name):
        key = "tables/" + name
        p = self.download(key)
        digest = checksum(p)
        if digest != self.index.at[key, "sha256"]:
            raise ValueError(f"Input checksum mismatch for {name}")
        self.used[key] = digest
        return p

    def read(self, name):
        return pd.read_csv(self.file(name), compression="gzip" if name.endswith(".gz") else None)

    def companion(self, local_path=None):
        # Use the same public, immutable source as the independent discovery test replay.
        from io import BytesIO
        from urllib.request import urlopen

        repo = STUDY["collaborator_code"]["repo"]
        revision = STUDY["collaborator_code"]["revision"]
        url = (
            f"https://raw.githubusercontent.com/{repo}/{revision}/analyses/"
            "nature_submission_fig5_7_supp14_23_20261122/data/"
            "fig7_eskd_276_acute_samples_metadata_and_43pct.csv"
        )
        if local_path is None:
            with urlopen(url, timeout=45) as response:
                payload = response.read()
        else:
            payload = Path(local_path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != COMPANION_SHA:
            raise ValueError("Figure 7 companion data checksum mismatch")
        self.used[url] = COMPANION_SHA
        return pd.read_csv(BytesIO(payload))
