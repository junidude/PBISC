"""Release sampler arithmetic copied from the audited standalone sampler.

CPU per-cell RNG and eta=0 preserve the original seed and gating semantics.
This module does not load pickle checkpoints or depend on a training corpus.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Mapping, Any
import numpy as np
import torch
from pbisc_sdd.data import SparseValueScaler, condition_with_measurement_context
from pbisc_sdd.diffusion import SparseDataDiffusion
from pbisc_sdd.experiment import ExternalBulkConditions
FULL_CONDITIONER_STATE_SCHEMA = "model7.annotation_free_conditioner.v1"
StandaloneBundle = Any

@dataclass
class EmbeddedAnnotationFreeConditioner:
    """Self-contained replica of Model 7's ``AnnotationFreeConditioner``.

    ``subset_conditioner_from_state`` needs a class that can be constructed
    with ``n_genes=...`` and then rehydrated with ``load_state_dict``.  The
    canonical class lives in the sibling Model 7 repository, which the second
    machine may not have.  This replica implements exactly the same arithmetic
    and the same serialization contract; ``tests/test_sample_sdd_standalone.py``
    asserts bit-identical ``transform`` output against the real class whenever
    the Model 7 source tree is importable.
    """

    n_genes: int
    eps: float = 1.0e-6
    clip_z: float = 8.0
    gene_mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    gene_std_: np.ndarray | None = field(default=None, init=False, repr=False)
    scalar_mean_: np.ndarray | None = field(default=None, init=False, repr=False)
    scalar_std_: np.ndarray | None = field(default=None, init=False, repr=False)
    fitted_: bool = field(default=False, init=False)

    SCALAR_FEATURE_NAMES = (
        "bulk_total_log1p",
        "bulk_per_cell_log1p",
        "bulk_detected_fraction",
        "bulk_log_mean",
        "bulk_log_std",
        "bulk_top1pct_mass_fraction",
    )

    def __post_init__(self) -> None:
        if int(self.n_genes) <= 0:
            raise ValueError("n_genes must be positive")
        if not np.isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not np.isfinite(self.clip_z) or self.clip_z <= 0:
            raise ValueError("clip_z must be finite and positive")

    @property
    def dim(self) -> int:
        return int(self.n_genes) + len(self.SCALAR_FEATURE_NAMES)

    @property
    def feature_names(self) -> list[str]:
        return [f"bulk_gene::{index}" for index in range(int(self.n_genes))] + list(
            self.SCALAR_FEATURE_NAMES
        )

    def _raw_bulk(self, bulk_log1p: np.ndarray) -> np.ndarray:
        bulk = np.asarray(bulk_log1p, dtype=np.float64)
        if bulk.shape != (int(self.n_genes),):
            raise ValueError(
                f"bulk_log1p must have shape ({self.n_genes},), got {tuple(bulk.shape)}"
            )
        if not np.isfinite(bulk).all():
            raise ValueError("bulk_log1p contains NaN or Inf")
        raw = np.expm1(bulk)
        if float(raw.min(initial=0.0)) < -self.eps:
            raise ValueError("bulk_log1p decodes to negative counts")
        return np.maximum(raw, 0.0)

    def _feature_parts(
        self, bulk_log1p: np.ndarray, recipe_k: int
    ) -> tuple[np.ndarray, np.ndarray]:
        k = int(recipe_k)
        if k <= 0:
            raise ValueError("recipe_k must be positive")
        bulk = np.asarray(bulk_log1p, dtype=np.float64)
        raw = self._raw_bulk(bulk)
        total = max(float(raw.sum()), self.eps)
        size_factor = total / float(k)
        normalized_bulk = np.log1p(raw / max(size_factor, self.eps)).astype(np.float64)
        sorted_raw = np.sort(raw)
        top_n = max(1, int(np.ceil(0.01 * sorted_raw.size)))
        scalar = np.asarray(
            [
                np.log1p(total),
                np.log1p(total / float(k)),
                float((raw > 0).mean()),
                float(bulk.mean()),
                float(bulk.std()),
                float(sorted_raw[-top_n:].sum() / total),
            ],
            dtype=np.float64,
        )
        return normalized_bulk, scalar

    def transform(self, bulk_log1p: np.ndarray, recipe_k: int) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("conditioner must be restored from a checkpoint first")
        genes, scalars = self._feature_parts(bulk_log1p, recipe_k)
        gene_z = (genes - self.gene_mean_) / np.maximum(self.gene_std_, self.eps)
        scalar_z = (scalars - self.scalar_mean_) / np.maximum(self.scalar_std_, self.eps)
        condition = np.concatenate(
            [
                np.clip(gene_z, -self.clip_z, self.clip_z),
                np.clip(scalar_z, -self.clip_z, self.clip_z),
            ]
        ).astype(np.float32, copy=False)
        if condition.shape != (self.dim,) or not np.isfinite(condition).all():
            raise RuntimeError("condition has an invalid shape or non-finite values")
        return condition

    def state_dict(self) -> dict[str, object]:
        if not self.fitted_:
            raise RuntimeError("cannot serialize an unrestored conditioner")
        return {
            "schema_version": FULL_CONDITIONER_STATE_SCHEMA,
            "condition_mode": "bio_bulk_depth",
            "n_genes": int(self.n_genes),
            "dim": int(self.dim),
            "eps": float(self.eps),
            "clip_z": float(self.clip_z),
            "feature_names": self.feature_names,
            "gene_mean": np.asarray(self.gene_mean_, dtype=np.float32),
            "gene_std": np.asarray(self.gene_std_, dtype=np.float32),
            "scalar_mean": np.asarray(self.scalar_mean_, dtype=np.float32),
            "scalar_std": np.asarray(self.scalar_std_, dtype=np.float32),
        }

    def load_state_dict(
        self, state: Mapping[str, object]
    ) -> "EmbeddedAnnotationFreeConditioner":
        if state.get("schema_version") != FULL_CONDITIONER_STATE_SCHEMA:
            raise ValueError("unsupported annotation-free conditioner state schema")
        if int(state.get("n_genes", -1)) != int(self.n_genes):
            raise ValueError("conditioner state n_genes does not match")
        if list(state.get("feature_names", [])) != self.feature_names:
            raise ValueError("conditioner state feature layout does not match")
        expected_shapes = {
            "gene_mean": (int(self.n_genes),),
            "gene_std": (int(self.n_genes),),
            "scalar_mean": (len(self.SCALAR_FEATURE_NAMES),),
            "scalar_std": (len(self.SCALAR_FEATURE_NAMES),),
        }
        values: dict[str, np.ndarray] = {}
        for name, shape in expected_shapes.items():
            value = np.asarray(state.get(name), dtype=np.float32)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(
                    f"conditioner state {name} must have finite shape {shape}"
                )
            values[name] = value
        if (values["gene_std"] <= 0).any() or (values["scalar_std"] <= 0).any():
            raise ValueError("conditioner state standard deviations must be positive")
        self.gene_mean_ = values["gene_mean"]
        self.gene_std_ = values["gene_std"]
        self.scalar_mean_ = values["scalar_mean"]
        self.scalar_std_ = values["scalar_std"]
        self.fitted_ = True
        return self


@torch.no_grad()
def generate_external_bulks_cpu_noise(
    diffusion: SparseDataDiffusion,
    external: ExternalBulkConditions,
    *,
    device: torch.device,
    scaler: SparseValueScaler,
    batch_size: int,
    steps: int,
    eta: float,
    active_logit_threshold: float,
    support_readout: str = "threshold",
    artifact_profile: str = "full",
    seed: int,
) -> dict[str, object]:
    """Mirror of ``experiment.generate_external_bulks`` with CPU-drawn noise.

    The only difference from the canonical function is that the per-cell
    generator lives on the CPU and the stacked noise is transferred to
    ``device`` afterwards, so the draw is identical on every host.  The per-cell
    seed formula, the ``diffusion.sample`` call and the returned dictionary are
    unchanged, and the canonical batching (one bulk at a time, cells numbered
    globally within a bulk) is what makes the result independent of
    ``batch_size``.
    """

    if artifact_profile not in ("full", "benchmark"):
        raise ValueError("artifact_profile must be 'full' or 'benchmark'")
    if support_readout not in ("threshold", "bernoulli"):
        raise ValueError(
            "support_readout must be 'threshold' or 'bernoulli', "
            f"got {support_readout!r}"
        )

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if float(eta) != 0.0:
        raise ValueError(
            "external generation currently requires eta=0 so results remain "
            "independent of sampling batch size"
        )
    generated: list[np.ndarray] = []
    generated_counts: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    support_masks: list[np.ndarray] = []
    logits: list[np.ndarray] = []
    sample_index: list[np.ndarray] = []
    for index, (base, available, count) in enumerate(
        zip(
            external.base_conditions,
            external.output_availability_mask,
            external.cells_per_bulk,
            strict=True,
        )
    ):
        remaining = int(count)
        produced_for_bulk = 0
        while remaining > 0:
            take = min(int(batch_size), remaining)
            base_tensor = torch.from_numpy(np.repeat(base[None, :], take, axis=0)).to(
                device=device, dtype=torch.float32
            )
            availability_tensor = torch.from_numpy(
                np.repeat(available[None, :], take, axis=0)
            ).to(device=device, dtype=torch.bool)
            bulk_mask_tensor = torch.from_numpy(
                np.repeat(
                    external.bulk_measurement_fraction[index][None, :], take, axis=0
                )
            ).to(device=device, dtype=torch.float32)
            condition = condition_with_measurement_context(
                base_tensor, bulk_mask_tensor, availability_tensor
            )
            noise_rows: list[torch.Tensor] = []
            for local_index in range(take):
                cell_seed = (
                    int(seed)
                    + index * 10_000_019
                    + produced_for_bulk
                    + local_index
                ) % (2**63 - 1)
                # Always CPU: a device generator would change the draw between
                # PyTorch builds and between CPU and CUDA hosts.
                cell_generator = torch.Generator(device="cpu").manual_seed(cell_seed)
                noise_rows.append(
                    torch.randn(
                        diffusion.state_dim,
                        device="cpu",
                        dtype=condition.dtype,
                        generator=cell_generator,
                    )
                )
            initial_noise = torch.stack(noise_rows, dim=0).to(device=device)
            sample = diffusion.sample(
                condition,
                steps=int(steps),
                eta=float(eta),
                active_logit_threshold=float(active_logit_threshold),
                availability_mask=availability_tensor,
                initial_noise=initial_noise,
                clamp_values_min=0.0,
            )
            if not bool(torch.isfinite(sample.dense_values).all()) or not bool(
                torch.isfinite(sample.active_logits).all()
            ):
                raise FloatingPointError(
                    "external sampler produced non-finite predictions"
                )
            dense_log = scaler.from_unit_tensor(sample.dense_values.clamp(0.0, 1.0))
            # The support head is trained with a binary cross-entropy against the measured
            # detected/not-detected target, so its logits are a per-gene detection probability.
            # ``threshold`` keeps the sealed module's decision rule (probability above
            # ``sigmoid(active_logit_threshold)``), which maximizes per-gene accuracy and needs a
            # hand-set cut.  ``bernoulli`` instead draws each gene from its own probability: the
            # expected number of detected genes is then the sum of those probabilities, with no free
            # parameter, and it follows the condition from cell to cell.  The draw is built here
            # rather than in ``src/pbisc_sdd`` because that package is sealed by the completed-run
            # PRELAUNCH manifests; the sealed sampler already returns the logits this needs.
            active_mask = sample.active_mask
            if support_readout == "bernoulli":
                probability = torch.sigmoid(sample.active_logits.to(dtype=torch.float32))
                draw_rows: list[torch.Tensor] = []
                for local_index in range(take):
                    support_seed = (
                        int(seed)
                        + 7_919
                        + index * 10_000_019
                        + produced_for_bulk
                        + local_index
                    ) % (2**63 - 1)
                    # Always CPU, for the same reason the initial noise is drawn on the CPU.
                    support_generator = torch.Generator(device="cpu").manual_seed(support_seed)
                    draw_rows.append(
                        torch.rand(
                            probability.shape[1],
                            device="cpu",
                            dtype=torch.float32,
                            generator=support_generator,
                        )
                    )
                draw = torch.stack(draw_rows, dim=0).to(device=probability.device)
                active_mask = (draw < probability) & availability_tensor
            output = torch.where(
                active_mask, dense_log, torch.zeros_like(dense_log)
            )
            if not bool(torch.isfinite(output).all()):
                raise FloatingPointError("external generation produced NaN or Inf")
            generated.append(output.cpu().numpy().astype(np.float32))
            generated_counts.append(
                torch.expm1(output).clamp_min(0.0).cpu().numpy().astype(np.float32)
            )
            masks.append((output > 0).cpu().numpy())
            support_masks.append(active_mask.cpu().numpy())
            if artifact_profile == "full":
                logits.append(sample.active_logits.cpu().numpy().astype(np.float32))
            sample_index.append(np.full(take, index, dtype=np.int64))
            remaining -= take
            produced_for_bulk += take
    result = {
        "generated_log1p": np.concatenate(generated, axis=0),
        "generated_counts": np.concatenate(generated_counts, axis=0),
        "active_mask": np.concatenate(masks, axis=0),
        "support_mask": np.concatenate(support_masks, axis=0),
        **({"active_logits": np.concatenate(logits, axis=0)} if artifact_profile == "full" else {}),
        "bulk_index": np.concatenate(sample_index, axis=0),
        "sample_ids": external.sample_ids,
        "bulk_measurement_fraction": external.bulk_measurement_fraction,
        "output_availability_mask": external.output_availability_mask,
        "recipe_k": external.recipe_k,
        "cells_per_bulk": external.cells_per_bulk,
        "input_condition_path": str(external.input_path),
        "input_condition_sha256": external.input_sha256,
        "batch_size": int(batch_size),
        "steps": int(steps),
        "eta": float(eta),
        "active_logit_threshold": float(active_logit_threshold),
        "seed": int(seed),
    }
    return result


def verify_output_contract(
    preview: Mapping[str, object], bundle: StandaloneBundle
) -> dict[str, object]:
    """Fail loudly rather than write a silently invalid NPZ."""

    generated = np.asarray(preview["generated_log1p"], dtype=np.float32)
    counts = np.asarray(preview["generated_counts"], dtype=np.float32)
    active = np.asarray(preview["active_mask"], dtype=bool)
    availability = np.asarray(preview["output_availability_mask"], dtype=bool)
    bulk_index = np.asarray(preview["bulk_index"], dtype=np.int64)
    gene_ids = np.asarray(preview["gene_ids"]).astype(str)

    if not np.isfinite(generated).all():
        raise FloatingPointError("generated_log1p contains NaN or Inf")
    if bool((generated < 0).any()):
        raise ValueError("generated_log1p contains negative values")
    if not np.array_equal(gene_ids, bundle.gene_ids.astype(str)):
        raise ValueError("output gene order differs from the checkpoint panel")
    if generated.shape[1] != int(bundle.gene_ids.size):
        raise ValueError("output gene axis differs from the checkpoint panel size")
    if not np.array_equal(active, generated > 0):
        raise ValueError("active_mask is not exactly generated_log1p > 0")
    # ``generated_counts`` must be ``expm1(generated_log1p)``.  The gate is a
    # few-ULP tolerance rather than bitwise equality because ``expm1`` is not
    # device-invariant: CUDA and CPU kernels differ by about one float32 ULP,
    # so a bitwise gate would reject any output generated on a GPU and then
    # re-checked on a CPU.  Both observed gaps are reported.
    expected_counts = torch.expm1(torch.from_numpy(generated)).clamp_min(0.0).numpy()
    torch_gap = float(
        np.abs(counts.astype(np.float64) - expected_counts.astype(np.float64)).max(
            initial=0.0
        )
    )
    if not np.allclose(counts, expected_counts, rtol=1e-6, atol=0.0):
        raise ValueError(
            "generated_counts is not expm1(generated_log1p) within float32 "
            f"tolerance (max abs gap {torch_gap:g})"
        )
    numpy_counts = np.expm1(generated).astype(np.float32)
    numpy_gap = float(
        np.abs(counts.astype(np.float64) - numpy_counts.astype(np.float64)).max(
            initial=0.0
        )
    )
    per_cell_availability = availability[bulk_index]
    unavailable = ~per_cell_availability
    if bool((generated[unavailable] != 0).any()):
        raise ValueError("unavailable genes must be exactly zero")
    return {
        "cells": int(generated.shape[0]),
        "genes": int(generated.shape[1]),
        "unavailable_nonzero": 0,
        "counts_numpy_expm1_max_gap": numpy_gap,
        "counts_torch_expm1_max_gap": torch_gap,
        "generated_zero_fraction": float(
            ((generated == 0) & per_cell_availability).sum()
            / max(int(per_cell_availability.sum()), 1)
        ),
        "max_generated_log1p": float(generated.max(initial=0.0)),
    }
