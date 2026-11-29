# Migration to the diffusion release

The code that preceded this release is kept in the private development
history of the project (tag `legacy-pre-diffusion-20260916`) and is not part of
this repository. Existing training directories were not moved or edited to
produce this release.

| Previous component | Release component |
| --- | --- |
| Model8 denoiser, diffusion, EMA and experiment modules | `src/pbisc_sdd/` |
| Model7 annotation-free conditioner and E2 reader | `src/model7_no_annotation/` |
| Model8 standalone checkpoint inference | `src/pbisc/inference/` |
| Script-only training entrypoints | `src/pbisc/training/` |
| Source/index/top-up assets across research directories | Versioned HF dataset archives and a relocation manifest |

`pbisc` is the public API. Internal module names are deliberately retained in
this release to preserve checkpoint keys and isolate packaging changes from
mathematical changes. Original effective configurations are retained alongside
portable training profiles. The original upstream `reference_commit` is not a
PBiSC code revision; release provenance records both separately.

The historical HF CVAE/refiner snapshot is revision
`b1b84d60ea084bcd12fb14747d3dc485fb61ec53`. Historical checkpoint paths remain
resolvable at that revision. Diffusion bundles live under `variants/` and use
explicit immutable revisions. Legacy `.pt` files are never loaded automatically
by the public inference bundle loader.

Local-only source/configuration snapshots from both research hosts are also
preserved outside Git, with their hashes recorded in the release receipt.
Remote tags alone cannot preserve untracked local work.
