"""Generate integer single-cell counts from a prepared bulk condition using the paper sampler."""

import argparse
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from pbisc.inference._sampling import generate_external_bulks_cpu_noise
from seeding import NOISE_POLICY, stable_sample_offsets
from pbisc.inference import PBISCPipeline
from pbisc_sdd.experiment import load_external_bulk_conditions
from workflow import BASE_VARIANT, MODEL, MODEL_REVISION, model_file, new_output


CLINICAL_COHORTS = {
    "clinical-sepsis-draw1": "ye2026_sepsis",
    "clinical-covid-draw1": "imperial_eskd",
}


def count_batches(pipeline, external, sizes, batch_size, seed, offsets):
    for i, n_cells in enumerate(sizes):
        row = slice(i, i + 1)
        one = replace(
            external,
            base_conditions=external.base_conditions[row],
            bulk_measurement_fraction=external.bulk_measurement_fraction[row],
            output_availability_mask=external.output_availability_mask[row],
            sample_ids=external.sample_ids[row],
            recipe_k=external.recipe_k[row],
        )
        for start in range(0, int(n_cells), batch_size):
            take = min(batch_size, int(n_cells) - start)
            chunk = replace(one, cells_per_bulk=np.array([take]))
            # Rebase the per-cell RNG on its original bulk and cell indices, exactly as in the paper.
            result = generate_external_bulks_cpu_noise(
                pipeline.diffusion,
                chunk,
                device=pipeline.device,
                scaler=pipeline.scaler,
                seed=seed + offsets[i] + start,
                steps=50,
                eta=0.0,
                batch_size=take,
                active_logit_threshold=0.0,
                support_readout="bernoulli",
                artifact_profile="benchmark",
            )
            counts = np.ceil(result["generated_counts"])
            if not np.isfinite(counts).all() or float(counts.max()) > np.iinfo(np.int32).max:
                raise OverflowError("Generated counts cannot be represented as finite int32")
            yield counts.astype("<i4", order="C")


def sample(args):
    if args.device == "cuda":
        from pbisc.device_policy import check_gpu_launch_policy

        check_gpu_launch_policy()
    example = args.example
    path = model_file("methods-20261123/synthetic_conditions.npz") if example else args.conditions
    local_bundle = Path(args.model).expanduser() / "manifest.json"
    variant = args.variant if local_bundle.is_file() else args.variant or BASE_VARIANT
    pipeline = PBISCPipeline.from_pretrained(
        args.model, revision=args.revision, variant=variant, device=args.device
    )
    external = load_external_bulk_conditions(path, pipeline._streams(), default_cells_per_bulk=4000)
    sizes = (
        external.cells_per_bulk
        if args.cells_per_bulk is None
        else np.full(len(external.sample_ids), args.cells_per_bulk, dtype=np.int64)
    )
    cohort = args.cohort or CLINICAL_COHORTS.get(pipeline.config["variant"])
    if cohort:
        with np.load(path, allow_pickle=False) as data:
            if "sample_ids" not in data:
                raise ValueError(
                    "Sample-ID seeding requires explicit unique sample_ids in the condition NPZ"
                )
        by_id = stable_sample_offsets(cohort, external.sample_ids, args.seed)
        offsets = [by_id[str(key)] for key in external.sample_ids]
    else:
        offsets = [i * 10_000_019 for i in range(len(sizes))]
    shape = (sum(map(int, sizes)), len(pipeline.gene_ids))
    stored = dict(
        bulk_index=np.repeat(np.arange(len(sizes)), sizes),
        sample_ids=external.sample_ids.astype(str),
        gene_ids=pipeline.gene_ids,
        seed=args.seed,
        steps=50,
        source_checkpoint_sha256=pipeline.provenance["source_checkpoint_sha256"],
        bundle_manifest_sha256=pipeline.manifest_sha256,
        condition_sha256=external.input_sha256,
        support_readout="bernoulli",
        count_readout="ceiling",
        noise_policy=NOISE_POLICY if cohort else "row-index",
        seed_cohort=cohort or "",
    )
    with (
        new_output(args.output) as stream,
        ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive,
    ):
        with archive.open("counts.npy", "w", force_zip64=True) as member:
            np.lib.format.write_array_header_2_0(
                member, dict(descr="<i4", fortran_order=False, shape=shape)
            )
            for counts in count_batches(
                pipeline, external, sizes, args.batch_size, args.seed, offsets
            ):
                member.write(counts.tobytes())
        for name, values in stored.items():
            buffer = BytesIO()
            np.save(buffer, values, allow_pickle=False)
            archive.writestr(name + ".npy", buffer.getvalue())
    print(f"{args.output}: {shape[0]} cells × {shape[1]} genes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--conditions", type=Path, help="Aligned full-axis condition NPZ")
    modes.add_argument(
        "--example", action="store_true", help="Fetch the pinned two-cell synthetic bulk example"
    )
    parser.add_argument("--output", type=Path, required=True, help="New output NPZ")
    parser.add_argument(
        "--model", default=MODEL, help="Hub model repo, local repo, or local merged bundle"
    )
    parser.add_argument("--variant", help=f"Hub variant (default: {BASE_VARIANT})")
    parser.add_argument(
        "--revision", default=MODEL_REVISION, help="Immutable model commit for a Hub model"
    )
    parser.add_argument(
        "--cells-per-bulk", type=int, help="Override cells per input; default: NPZ setting or 4000"
    )
    parser.add_argument("--seed", type=int, default=20260928)
    parser.add_argument(
        "--cohort",
        help="Cohort token for sample-ID seeding; inferred for the two deployed variants",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.batch_size < 1 or (args.cells_per_bulk is not None and args.cells_per_bulk < 1):
        parser.error("batch size and output cell count must be positive")
    sample(args)


if __name__ == "__main__":
    main()
