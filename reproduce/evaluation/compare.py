"""Compare aligned observed and generated per-gene pseudobulks or disease effects."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "junidude14/PBISC-data"
REVISION = "fe44af3987179da9c7ca429818341f1db82d3d78"
TABLES = "paper-data/2026-11-23/tables/bulk_gene_tests"

def _vectors(observed: np.ndarray, generated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray(observed, dtype=np.float64)
    generated = np.asarray(generated, dtype=np.float64)
    if observed.ndim != 1 or generated.ndim != 1 or observed.shape != generated.shape:
        raise ValueError('observed/generated must have the same one-dimensional shape')
    return observed, generated


def _correlation(observed: np.ndarray, generated: np.ndarray) -> float:
    if observed.size < 2:
        return float('nan')
    x, y = observed - observed.mean(), generated - generated.mean()
    denominator = np.linalg.norm(x) * np.linalg.norm(y)
    if not np.isfinite(denominator) or denominator <= 0:
        return float('nan')
    return float(np.clip(np.dot(x, y) / denominator, -1., 1.))


def expression_agreement(observed1d: np.ndarray, generated1d: np.ndarray, *,
                         target_sum: float = 1e6) -> dict:
    """Pearson, RMSE and MAE on log1p-normalized count/rate pseudobulks.

    Both profiles must already share the caller's explicit measured gene axis.
    Each is separately normalized to ``target_sum`` before natural log1p.
    Missing cell-type profiles must not be passed as zero-filled observations.
    An undefined correlation retains valid errors with status ``partial``.
    """
    observed, generated = _vectors(observed1d, generated1d)
    if not np.isfinite(target_sum) or target_sum <= 0:
        raise ValueError('target_sum must be finite and positive')
    result = {'status': 'not_estimable', 'reason': '', 'n_genes': int(observed.size),
              'target_sum': float(target_sum), 'transform': 'log1p(normalize_total(target_sum))',
              'pearson_r': float('nan'), 'log1p_cpm_rmse': float('nan'),
              'log1p_cpm_mae': float('nan')}
    if not observed.size:
        result['reason'] = 'empty_gene_axis'
    elif not (np.isfinite(observed).all() and np.isfinite(generated).all()):
        result['reason'] = 'nonfinite_expression'
    elif (observed < 0).any() or (generated < 0).any():
        result['reason'] = 'negative_expression'
    elif observed.sum() <= 0 or generated.sum() <= 0:
        result['reason'] = 'zero_library'
    elif not np.isfinite(observed.sum()) or not np.isfinite(generated.sum()):
        result['reason'] = 'nonfinite_library'
    else:
        observed = np.log1p((observed / observed.sum()) * target_sum)
        generated = np.log1p((generated / generated.sum()) * target_sum)
        error = generated - observed
        result.update(pearson_r=_correlation(observed, generated),
                      log1p_cpm_rmse=float(np.sqrt(np.mean(error**2))),
                      log1p_cpm_mae=float(np.mean(np.abs(error))))
        finite = np.isfinite(result['pearson_r'])
        result.update(status='ok' if finite else 'partial',
                      reason='' if finite else 'constant_profile_or_fewer_than_two_genes')
    return result


def effect_size_agreement(observed_logfc: np.ndarray, generated_logfc: np.ndarray, *,
                          sign_tolerance: float = 0.) -> dict:
    """Compare aligned, already-defined disease effect vectors without refitting.

    Slope/intercept are OLS generated-on-observed with an intercept. Signed bias
    is generated minus observed. Sign accuracy uses genes with |observed| above
    tolerance; generated magnitudes at/below tolerance count as a missed effect.
    It is not a DEG significance test or a replacement for the saved CAT ranking.
    """
    observed, generated = _vectors(observed_logfc, generated_logfc)
    if not np.isfinite(sign_tolerance) or sign_tolerance < 0:
        raise ValueError('sign_tolerance must be finite and nonnegative')
    valid = np.isfinite(observed) & np.isfinite(generated)
    result = {'status': 'not_estimable', 'reason': '', 'n_genes': int(len(observed)),
              'n_valid_genes': int(valid.sum()), 'n_sign_genes': 0,
              'sign_tolerance': float(sign_tolerance), 'pearson_r': float('nan'),
              'mae': float('nan'), 'signed_bias': float('nan'), 'slope': float('nan'),
              'intercept': float('nan'), 'sign_accuracy': float('nan')}
    if not len(observed):
        result['reason'] = 'empty_gene_axis'
        return result
    if not valid.all():
        result['reason'] = 'nonfinite_effects'
        return result
    error = generated - observed
    centered = observed - observed.mean()
    denominator = float(np.dot(centered, centered))
    result.update(pearson_r=_correlation(observed, generated), mae=float(np.abs(error).mean()),
                  signed_bias=float(error.mean()))
    if len(observed) > 1 and denominator > 0:
        slope = float(np.dot(centered, generated - generated.mean()) / denominator)
        result.update(slope=slope, intercept=float(generated.mean() - slope * observed.mean()))
    eligible = np.abs(observed) > sign_tolerance
    result['n_sign_genes'] = int(eligible.sum())
    if eligible.any():
        predicted_sign = np.where(np.abs(generated) > sign_tolerance, np.sign(generated), 0.)
        result['sign_accuracy'] = float((np.sign(observed[eligible]) == predicted_sign[eligible]).mean())
    reasons = []
    if not np.isfinite(result['pearson_r']):
        reasons.append('constant_effect_or_fewer_than_two_genes')
    if not eligible.any():
        reasons.append('no_observed_effect_above_sign_tolerance')
    result.update(status='partial' if reasons else 'ok', reason=';'.join(reasons))
    return result


def compare_gene_tables(observed: pd.DataFrame, generated: pd.DataFrame, mode: str) -> dict:
    """Require the same unique gene family and align generated rows by gene ID."""
    for table in (observed, generated):
        if table.index.hasnans or not table.index.is_unique:
            raise ValueError("Gene IDs must be present and unique.")
    if set(observed.index) != set(generated.index):
        raise ValueError("Supply observed and generated tables on the same measured gene axis.")
    generated = generated.loc[observed.index]
    if mode == "expression":
        return expression_agreement(observed["count"], generated["count"])
    if mode != "effects":
        raise ValueError("Expected expression or effects.")
    result = effect_size_agreement(observed["logFC"], generated["logFC"])
    if ("deg" in observed) != ("deg" in generated):
        raise ValueError("Supply DEG calls for both tables, or omit both.")
    if "deg" in observed:
        calls = []
        for table in (observed, generated):
            column = table["deg"]
            if not column.isin([True, False]).all():
                raise ValueError("The deg column requires Boolean or 0/1 calls for all genes.")
            calls.append(column.to_numpy(dtype=bool))
        truth, prediction = calls
        n_true, n_pred, hits = int(truth.sum()), int(prediction.sum()), int((truth & prediction).sum())
        result.update(reference_DEG_count=n_true, generated_DEG_count=n_pred, DEG_overlap=hits,
                      reference_DEG_recall=hits / n_true if n_true else None,
                      reference_DEG_precision=hits / n_pred if n_pred else None,
                      reference_DEG_F1=2 * hits / (n_true + n_pred) if n_true + n_pred else None)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["expression", "effects"])
    parser.add_argument("--observed", type=Path, help="CSV or CSV.GZ with a gene column")
    parser.add_argument("--generated", type=Path, help="CSV or CSV.GZ on the same gene axis")
    parser.add_argument("--example", action="store_true", help="Use public sepsis T-cell effect tables")
    args = parser.parse_args()
    if args.example:
        if args.mode != "effects" or args.observed or args.generated:
            parser.error("Use effects --example, or supply your own pair of files.")
        from huggingface_hub import hf_hub_download
        observed, generated = [
            hf_hub_download(DATASET, f"{TABLES}/deg_sepsis_Tcell_{source}.csv.gz",
                            revision=REVISION, repo_type="dataset")
            for source in ("Real", "PBISC")
        ]
    elif args.observed and args.generated:
        observed, generated = args.observed, args.generated
    else:
        parser.error("Provide both --observed and --generated or choose effects --example.")
    tables = [pd.read_csv(p, dtype={"gene": "string"}, index_col="gene") for p in (observed, generated)]
    values = compare_gene_tables(*tables, args.mode)
    print(json.dumps({k: None if isinstance(v, float) and not np.isfinite(v) else v
                      for k, v in values.items()}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
