---
name: toksearch-mds
description: MdsSignal for fetching MDSplus tree data — constructor args, location formats, TDI expressions, dims, and DIII-D efit01 signals via FDP/Pelican
user-invocable: false
license: Apache-2.0
compatibility: Claude Code
metadata:
  author: GA-FDP
  version: "2.0"
  url: https://ga-fdp.github.io/toksearch/
---

# TokSearch MdsSignal

The canonical MdsSignal documentation lives in the `toksearch` package docstring.

Access it with: `help(toksearch)` or `python -c "help(toksearch)"`

For detailed constructor parameters: `help(toksearch.MdsSignal)`

Covers: TDI expressions, location formats (None, 'pelican', path, remote, fdp://, MdsTreePath), multi-dimensional data with dims, and FDP/Pelican usage.

## Routing with `location=None`

Precedence: `${treename}_path` → `FDP_MDSIP_URL` (the device's `fdp://` mdsip relay, set by `fdp run`) → `default_tree_path` (tree files over Pelican via mdsip-pelican) → `TOKSEARCH_MDS_DEFAULT`.

- `location='pelican'` forces the `default_tree_path` thick client even when the relay is set.
- The thick client evaluates TDI locally, so PTDATA2-backed nodes need `ptdata` installed (fdp-core ships it).
