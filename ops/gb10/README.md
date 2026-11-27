# GB10 host execution

This host has coherent CPU/GPU unified memory. Before any CUDA or substantial
memory job, check the active memory guard, `ml-memory-guard --check`, and
`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader`.

Use `ml-run pbisc ...` (or the existing verified project launcher) for GPU work.
The launch must use `ml.slice`, the shared `/run/user/1000/ml-gpu0.lock`, zero
swap, and `OOMPolicy=kill`. Queue behind existing jobs; do not run another CUDA
job concurrently or terminate another job. These host rules also apply to tiny
CUDA tests. Read the host's current AGENTS.md policy for authoritative limits.

CPU dataset archiving and model export should run in bounded user-systemd units
with limited threads, `MemorySwapMax=0`, and positive `OOMScoreAdjust`. Stream
archives and checksums instead of loading entire matrices. Preserve upload and
export logs across interruptions; do not automatically restart OOM failures.
