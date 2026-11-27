"""Per-sample clinical seed offsets, invariant to sample order."""
import hashlib
import json

NOISE_POLICY = "sample-id-seed-sha256-v1"


def stable_sample_offsets(cohort, sample_ids, generation_seed):
    if type(generation_seed) is not int or not 0 <= generation_seed < 2**63 - 1:
        raise ValueError("generation seed must be an integer below 2**63-1")
    samples = [str(x) for x in sample_ids]
    if not cohort or not samples or any(not x for x in samples) or len(samples) != len(set(samples)):
        raise ValueError("nonempty unique sample IDs and cohort required")
    values = {}
    for sample in samples:
        key = json.dumps([NOISE_POLICY, str(cohort), sample, generation_seed], ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
        values[sample] = int.from_bytes(hashlib.sha256(key).digest(), "big") % (2**61)
    if len(set(values.values())) != len(values):
        raise ValueError("sample seed offset collision")
    return values
