# Benchmarks

This directory stores larger-graph inputs for the edge-of-chaos scans.

## Included

- `gset/G6`
  - source: https://web.stanford.edu/~yyye/yyye/Gset/G6
  - interpreted as a weighted MAX-CUT graph and converted to Ising couplings by `J = -W`
- `generated/dense700_seed1.pt`
  - created lazily on first `dense700` scan run
  - stores the frozen synthetic `700 x 700` dense `J_ij in {±1}` instance used for local edge-of-chaos scans

## Optional

- `k2000/k2000.pt`
- `k2000/k2000.csv`
- `k2000/k2000.csv.gz`

The current loader expects a local dense Ising matrix for `K2000`. Candidate public sources include:

- https://qubosolver.cs.hiroshima-u.ac.jp/files/k2000.csv.gz
- https://qubosolver.cs.hiroshima-u.ac.jp/files/k2000.utm.gz
