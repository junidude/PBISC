# 0.1%-floor panel campaign (GB10, two hosts)

Unattended two-host orchestration for the panel-width comparison described in
[`reproduce/floor01-panel-campaign.md`](../../../reproduce/floor01-panel-campaign.md). These are the
scripts as they ran, not a portable package: they use absolute project paths, this host's user
systemd units and the shared GPU lock.

```bash
# one panel to part 16 on this host, with a thermal gate and a restart budget
TIER=6k bash tools/train_one_panel.sh

# a whole leg: train each tier in turn, build the shared-panel annotator, then sample
TIERS='2k 6k' DO_ANNOTATOR=1 bash tools/gpu_queue.sh

# collect both hosts and score on the shared panel (sj_server_1)
bash tools/supervisor_server1.sh

# the ladder itself; tier sizes are a flag and the ranking is tier-independent, so adding a tier
# leaves the published tiers bit-identical
tools/build_floor01_ladder.py --source <1M ladder artifact> --output-dir <new artifact> \
  --tier-sizes '2k=2000,3k=3000,6k=6000,p15k=15114'
```

Every GPU stage goes through `ml-run`/`ml.slice`, takes the shared `/run/user/1000/ml-gpu0.lock`,
and pauses itself above 75 °C, resuming at 65 °C on a part checkpoint. A panel that fails is
retried six times and then abandoned so the rest of the campaign continues.

`scoring/` is the local scANVI-2980 benchmark harness these scores came from. It is not part of the
installable package and depends on this host's analysis trees.

`RESULTS.md` is the table the campaign wrote on completion; `CONFIG_INDEX.json` binds each panel to
its as-run config and its SHA-256.
