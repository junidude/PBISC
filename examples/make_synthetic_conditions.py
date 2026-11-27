"""Create a tiny artificial input to exercise the interface, not model quality."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--gene-panel', required=True, type=Path)
parser.add_argument('--output', required=True, type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error('output already exists')
with np.load(args.gene_panel, allow_pickle=False) as panel:
    genes = panel['full_gene_ids'].copy()
bulk = np.zeros((1, genes.size), dtype=np.float32)
bulk[:, 10:110] = np.arange(1, 101, dtype=np.float32)
measured = np.ones_like(bulk)
measured[:, :10] = 0
available = np.ones_like(bulk, dtype=np.uint8)
available[:, -10:] = 0
np.savez_compressed(args.output, gene_ids=genes, bulk_counts=bulk,
                    bulk_measurement_fraction=measured,
                    output_availability_mask=available,
                    recipe_k=np.array([4]), cells_per_bulk=np.array([2]),
                    sample_ids=np.array(['synthetic-interface-check']))
print(args.output)
