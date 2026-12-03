# Column placement strategies (distributed SPO-GBT column replication)

`train_distributed_gbt --column_placement_file <file> --column_replication r` (proto
`in_worker_oblique.column_placement_path`) replaces the random replica draw by a file. This package writes such
files. This README is the single definition of the format.

## File format (`# column_placement v1`)

Plain TSV, one row per line, columns referenced by data spec **name**:

```
# column_placement v1                 <- line 1, exactly (version line)
# any comment                         <- later lines starting with '#' and blank lines are ignored
num_workers<TAB>4                     <- required, must equal the training's worker count
owner<TAB><worker><TAB><column>       <- optional: if any owner row is present, every input feature exactly once
replica<TAB><worker><TAB><rank><TAB><column>   <- worker's ranking, ranks 0..n-1 (any row order)
```

Semantics, with C_w = the NUMERICAL input features worker w does not own (same set as the random path):

- Worker w holds the first `lround(r * |C_w|)` columns of its ranking. The count is the random path's formula
  (shared C++ code, `NumColumnReplicas`). One file ranking all of C_w therefore serves the whole r grid, and the
  replica sets nest (r1 < r2 gives a prefix).
- Owner rows replace the round-robin ownership deal (`LoadBalancer::Create`). Without them ownership is unchanged.
  A worker may own zero columns (it trains, `params/check_column_placement.py`).
- `--dump_column_placement <path>` writes the effective placement in this format: all owner rows, and per worker the
  full ranking (random path: the whole shuffled C_w before truncation, file path: the file's ranking).
- `--print_params_only` prints `column_placement=<sha256 of the file or ->` on the effective-params line.

Validation (InvalidArgument naming the row, opt builds too): bad version line, unknown column, column that is not an
input feature, worker out of range, replica column not NUMERICAL, duplicate column in one ranking, duplicate or
skipped rank, a worker ranking a column it owns, a ranking shorter than the prefix r needs, duplicate or missing
owner, missing or wrong `num_workers`. Also refused: a file without owner rows at r = 0 (no effect), a file with
`ship_foreign_columns`, a file or dump without sparse oblique splits.

## Workflow

1. Owners dump from the binary at the same data, W and harness flags (ownership depends only on the dataset cache,
   the features and W, `load_balancer.cc` `Initialize`): any run with `--dump_column_placement`, e.g. the r = 0
   distacc cell. Python never re-derives owners. `prior_model_gain_blocked` and `owner_dump_random` replay the dump's
   rankings as the random arm's, so they refuse a dump whose source line is not `# source: random seed=N`.
2. `make_placement.py --strategy <name> --owners_dump <dump> --train_csv <training fold> ... --out <file>` writes the
   file and `<file>.manifest.json` (strategy, inputs with sha256, placement sha256).
3. Driver: `run_kdd28_ydf_ec2.py --tables colrep_placement --profile kdd28_hao --placement_root <root>` reads
   `<root>/<strategy>/<dataset>__f<fold>__w<W>.tsv`, profile `kdd28_hao.colrep_<strategy>`, or `kdd28_hao.colrep_<strategy>_<grid>` with `--colrep_grid <grid>`
   (W = 16 grid: `w16_r0_to_25pct`). The binary's printed sha
   is drift-checked per cell and recorded as the CSV column `placement_sha`. The driver stops (exit 2) unless the
   manifest names this strategy, this file's sha256, this W, and the sha256 of the cell's own training fold (the
   leakage guard: a file scored on another fold's training rows is refused). Scores must be finite. The table has no `_driver_tables` entry
   in `params/eval_suites.json` yet: add `"colrep_placement": "kdd28_tabarena33"` or pass `--eval_suite`.

## Adding a scorer

One file per metric, `<metric>.py`, exposing `score(ctx) -> {column_name: float}` (higher = replicated first).
`ctx` carries `train_csv`, `columns` (the numerical candidates, from the dump) and the CLI options. Use the training
fold only, never the test fold. Register it in `make_placement.py` `STRATEGIES`, add a `kdd28_hao.colrep_<metric>`
sub-profile (copy `colrep_column_correlation`, set `column_placement`), and pass the driver
`--placement_strategies`.

Scorers: `prior_model_gain` (per column, the sum over a prior model's splits of gain / #split columns, optionally
only trees [0, T0), port of `colgain` in `ariel_notes/results/2026-11-23_informative_columns_*`),
`column_correlation` (max |Spearman| to any other column, constant columns dropped and ranked last).

Rearranged strategies (2026-12-01), built from a `prior_model_gain` file of the same dataset, fold, seed and W
(`--base_placement`, its manifest checked: strategy, training-fold sha256, owners dump sha256). Scorer
`base_placement_rank` rebuilds the file's global ranking G (needs W >= 3), each strategy has exactly one allocator
(`--allocator` naming another strategy's is refused):
`prior_model_gain_strided` (worker w ranks G[w], G[w+W], ... minus owned first, then the rest of C_w in G order. Past
about |C_w| / W replicas the tail is G's top columns again, shared by all workers), `prior_model_gain_blocked`
(worker 0 keeps its gain ranking, the others the dump's random ranking), `owner_dump_random` (control: every worker
replays the dump, must equal the random arm).

## Budget rule: equal per-worker counts

Allocators decide **which** columns a worker replicates, never **how many**: `rank_by_score` ranks all of C_w
(score descending, ties by name, deterministic) and the binary keeps `lround(r * |C_w|)`, the random path's count.
So at equal r every strategy and the random baseline hold the same number of replicas per worker. Python never
rounds r.
