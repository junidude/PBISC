#!/usr/bin/env bash
# Evaluate every diffusion checkpoint vs scSemiProfiler vs PBISC-VAE on the 2,980-gene panel,
# with ONE annotator (aifi_scanvi_2980_v1) labelling the generated cells AND the truth cells.
#
# Runs after annotate_all_2980.sh.  CPU only.
#
#   evaluate_all_2980.sh                 # every diffusion_* set that has scANVI labels
#   evaluate_all_2980.sh diffusion_6k_e4 # a subset
#   DRY_RUN=1 evaluate_all_2980.sh
#
# Per invocation: evaluate_generated_vs_truth.py with
#   --restrict-gene-ids-from queries_2980/gene_list_2980.json   (the verbatim 2,980 list)
#   --genes-tsv GSE135779_genes.tsv.gz                          (Ensembl joins only)
#   --labels-from-manifest                                      (PBMC5 + Other, from the scANVI manifest)
#   --truth-labels-parquet labels_scanvi2980/truth_target/labels.parquet
#   --deg-backend welch, common cell-type gate ON (both metric_summary.csv [BIBM-asymmetric]
#   and metric_summary_common_celltype_gate.csv are written)
# Outputs: analysis/scsemi_benchmark_diffusion_20260913/metrics_scanvi2980/
#   panel_2980_<set>/pbmc5_other/            3-method comparisons (diffusion_<set>, scSemiProfiler, PBISC-VAE)
#   panel_2980_all_diffusion/pbmc5_other/    all diffusion sets + both baselines in one gate
#   summary_tidy.csv
set -euo pipefail

PLAN=/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion/plans/aifi_scanvi_rebuild_20260916
# the generated NPZs are read from here; a campaign that keeps its cells in its own analysis
# directory (the 0.1%-floor ladder) passes ANALYSIS, as it already passes LABELS/OUT/GENE_LIST
ANALYSIS=${ANALYSIS:-/home/sj_server_1/PBISC/immun-pbmc-fm/model_8_sparse_data_diffusion/analysis/scsemi_benchmark_diffusion_20260913}
BULK2SC=/home/sj_server_1/PBISC/immun-pbmc-fm/bulk2sc-paper
BENCH=$BULK2SC/results/scsemiprofiler_vs_pbisc_heldout_20260629
SLE_INPUTS=$BENCH/inputs/004_A_GSE135779_SLE_PBMC/primary_kmeans
SCSEMI_H5AD=$BENCH/outputs/scsemiprofiler/004_A_GSE135779_SLE_PBMC/primary_kmeans/sle_primary_cap1500_default_budget_venvscvi_gpu2_20260629/generated_cells.h5ad
VAE_H5AD=$BENCH/outputs/pbisc_vae/004_A_GSE135779_SLE_PBMC/primary_kmeans/pbisc_b048_k1500_lib5e6_for_scsemi/generated_cells.h5ad
GENES_TSV=/home/sj_server_1/gblee/rna_llm/datasets/raw/GSE135779/GSE135779_genes.tsv.gz
EVALUATOR=$BULK2SC/scripts/evaluate_generated_vs_truth.py
EVAL_PY=${EVAL_PY:-/home/sj_server_1/miniforge3/envs/cxg_corpus/bin/python}
[[ -x "$EVAL_PY" ]] || EVAL_PY=/home/sj_server_1/miniforge3/envs/scanvi/bin/python
LABELS=${LABELS:-$ANALYSIS/labels_scanvi2980}
OUT=${OUT:-$ANALYSIS/metrics_scanvi2980}
GENE_LIST=${GENE_LIST:-$PLAN/queries_2980/gene_list_2980.json}
TRUTH_LABELS=$LABELS/truth_target/labels.parquet
DRY_RUN=${DRY_RUN:-0}
export CUDA_VISIBLE_DEVICES=""

for f in "$GENE_LIST" "$TRUTH_LABELS" "$LABELS/scSemiProfiler/labels.parquet" "$LABELS/PBISC-VAE/labels.parquet" "$SCSEMI_H5AD" "$VAE_H5AD" "$GENES_TSV"; do
  [[ -f "$f" ]] || { echo "missing prerequisite: $f" >&2; [[ "$DRY_RUN" == "1" ]] || exit 1; }
done

if [[ $# -gt 0 ]]; then
  SUBSET=1
  sets=("$@")
else
  SUBSET=0
  sets=()
  for d in "$LABELS"/diffusion_*/; do
    [[ -f "$d/labels.parquet" ]] && sets+=("$(basename "$d")")
  done
  if [[ ${#sets[@]} -eq 0 && "$DRY_RUN" == "1" ]]; then  # nothing annotated yet: show the plan from the built queries
    mapfile -t sets < <(python3 -c "import json;m=json.load(open('$PLAN/queries_2980/queries_manifest.json'));print('\n'.join(k for k,v in m['sets'].items() if k.startswith('diffusion_') and v.get('status')=='built'))")
  fi
fi
[[ ${#sets[@]} -gt 0 ]] || { echo "no diffusion_* label sets under $LABELS (run annotate_all_2980.sh first)" >&2; exit 1; }
[[ "$DRY_RUN" == "1" ]] || mkdir -p "$OUT" "$PLAN/logs"
echo "evaluator python=$EVAL_PY"
echo "diffusion sets=${sets[*]}"

common=(--truth-h5ad "$SLE_INPUTS/target_truth_sc.h5ad"
        --gene-panel "$SLE_INPUTS/gene_panel.csv"
        --genes-tsv "$GENES_TSV"
        --restrict-gene-ids-from "$GENE_LIST"
        --labels-from-manifest
        --truth-labels-parquet "$TRUTH_LABELS" --truth-labels-column celltype_l1_pred
        --input-manifest "$SLE_INPUTS/input_manifest.json"
        --deg-backend welch --common-celltype-gate --sum-dtype native)

run_eval() {  # name out_dir method-args...
  local name=$1 out_dir=$2; shift 2
  local log=$PLAN/logs/evaluate_2980_${name}_$(date +%Y%m%dT%H%M%S).log
  local cmd=("$EVAL_PY" "$EVALUATOR" "${common[@]}" "$@" --out-dir "$out_dir")
  echo "[$name] ${cmd[*]}"
  if [[ "$DRY_RUN" == "1" ]]; then return 0; fi
  mkdir -p "$out_dir"
  "${cmd[@]}" 2>&1 | tee "$log"
}

baselines=(--method scSemiProfiler "$SCSEMI_H5AD" "$LABELS/scSemiProfiler/labels.parquet"
           --method PBISC-VAE "$VAE_H5AD" "$LABELS/PBISC-VAE/labels.parquet")

all_methods=(); skipped=()
for set in "${sets[@]}"; do
  tag=${set#diffusion_}
  npz=$ANALYSIS/generated_${tag}.npz
  # a set keeps its labels and its metrics after its cells have been pruned for disk. Such a set is
  # dropped from this run instead of taking the whole run down with it, which is what it used to do.
  [[ -f "$npz" ]] || { echo "[$set] SKIPPED, NPZ pruned: $npz" >&2; skipped+=("$set"); continue; }
  # the diffusion method first: --labels-from-manifest takes the 6-way label list from it
  run_eval "$set" "$OUT/panel_2980_${set}/pbmc5_other" --method "$set" "$npz" "$LABELS/$set/labels.parquet" "${baselines[@]}"
  all_methods+=(--method "$set" "$npz" "$LABELS/$set/labels.parquet")
done
(( ${#all_methods[@]} )) || { echo "no set in this run still has its NPZ; nothing evaluated" >&2; exit 1; }
# panel_2980_all_diffusion is the comparison of EVERY diffusion set, so it is rebuilt only by a run
# that really covered them all; a subset run or a run with pruned cells leaves the existing one alone
if (( SUBSET == 0 && ${#skipped[@]} == 0 )); then
  run_eval all_diffusion "$OUT/panel_2980_all_diffusion/pbmc5_other" "${all_methods[@]}" "${baselines[@]}"
else
  echo "all_diffusion left untouched (subset=$SUBSET, skipped ${#skipped[@]}: ${skipped[*]:-none})"
fi

if [[ "$DRY_RUN" == "1" ]]; then exit 0; fi
"$EVAL_PY" - "$OUT" <<'EOF'
import json, sys
from pathlib import Path
import pandas as pd
out = Path(sys.argv[1]); rows = []
for d in sorted(out.glob("panel_2980_*/pbmc5_other")):
    man = json.loads((d / "evaluation_manifest.json").read_text())
    for gate, fn in (("bibm_asymmetric", "metric_summary.csv"), ("common_celltype_gate", "metric_summary_common_celltype_gate.csv")):
        if not (d / fn).exists():
            continue
        f = pd.read_csv(d / fn)
        f.insert(0, "comparison", d.parent.name.replace("panel_2980_", ""))
        f.insert(1, "panel_genes", man["genes"])
        f.insert(2, "celltype_gate", gate)
        f.insert(3, "gate_celltypes", ";".join(man.get("common_celltype_gate") or []))
        f.insert(4, "truth_label_source", man.get("truth_label_source"))
        f["metrics_dir"] = str(d)
        rows.append(f)
tidy = pd.concat(rows, ignore_index=True)
tidy.to_csv(out / "summary_tidy.csv", index=False)
print(tidy.to_string(index=False))
print(f"wrote {out / 'summary_tidy.csv'}")
EOF
