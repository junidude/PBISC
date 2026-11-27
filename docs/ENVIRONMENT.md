# Environments

`pyproject.toml` gives supported dependency ranges.
`releases/requirements-cpu-tested.txt` records direct and key runtime versions;
`releases/cpu-tested-environment.json` records actual Python/platform/build.
These are tested environment records, not a full transitive lock for every platform.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r releases/requirements-cpu-tested.txt
python -m pip install --no-deps -e .
```

Original GB10 training used Python 3.12 and PyTorch
`2.12.0.dev20260306+cu128`. Release CPU checks use the separately recorded stable
environment. Existing training environments were not upgraded or modified.
Cross-device/version numerical identity requires validation; identical seeds
alone are insufficient.
