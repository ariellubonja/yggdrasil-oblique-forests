# Oblique RF performance research — auto-loaded context

Be concise.

**Responses under 100 words unless the user explicitly asks for more (user directive, 2026-10-24).**
Reason: ADHD-friendly output; long replies get skipped.

`oblique_context/OBLIQUE_CONTEXT.md` is the lean code-map core, auto-loaded below. Deeper detail is
sharded into sibling files under `oblique_context/`, read on demand via the router table in the core.
Measured facts, dataset inventory, recipes and the history behind the rules below:
`oblique_context/runs_and_datasets.md`.

## Where project state lives (decided 2026-09-03)

Claude Code is the hub and this repo is the source of truth.

- **Priorities** — artifact https://claude.ai/code/artifact/5e6cba26-c7a9-4ef5-ae0b-8474286de890
  (state = JSON in `<script id="appdata">`, boards → items `{t, tier: S/A/B/C/D/Done, k}`). **Read or
  republish only when the user asks; never at session start (2026-10-24).** Project boards: "Vec Adaptive -
  Results", "Vec Adaptive - Writing", "Distributed GBT", "SPO Future Work"; "Jobs", "PhD", Daily are
  personal — leave them. **Read-only snapshot, no live watch (2026-09-17):** read once with
  `action: "read"`; never watch it. After any read or publish run `ArtifactComments action: "watch"` (no
  url) and, if the board is listed, stop it with `on: false`.
- **Google Drive** (connector acts as the user). Project folder `15WAf1xfDQhGxyqt6whJvfoGoaJjrGl7_`.
  "Oblique RF Work Journal" `1hxgMZm3lmtWtLB_h6WLLSwgw6kohxnumLNUhjM2Nb_I` (read-only for agents);
  "Venues" `1OV8YXAnz2nqWmGA6QBIW2sHKlK8pmuIVeEKbMf_fkDg`. `Results/` (`1uqNO9vyD7EucxvlLGpqxq5a73fBm_VCA`)
  and `PRs/` (`1jby_ffbw7sDIimRvF-8VV-Y8KLT2t7pV`) hold result Sheets: upload CSVs with `create_file`
  (becomes a Sheet), PNGs with `disableConversionToGoogleType=true`. The connector cannot edit existing
  Docs/Sheets — always create new files.
- **Papers** — Overleaf MCP ids (config `~/.config/overleaf-mcp/projects.json`); **always pass
  `projectName`**, there is no default:
  - `ydf-vectorized-adaptive` — SPO-RF paper, snapshot `paper/vectorized_adaptive_spaa27`.
  - `ydf-distributed-spo-gbt` — distributed SPO-GBT paper, snapshot `paper/distributed_spo_gbt_kdd27`.
  - `ydf-gpu-resident-spo` — GPU-resident SPO tree training ("Apply Projection") paper, no repo snapshot (added 2026-12-04).
    **A labmate's lead project (user directive, 2026-12-04): never read, edit or push it unless the user explicitly asks.**
  - `CV` is personal, leave it.
  **"The paper" / "my paper" = the KDD28 distributed SPO-GBT paper unless the user names another
  (2026-11-02).**
  **Venue is KDD 2027, second (January) cycle (user correction, 2026-12-10):** abstract Jan 18, paper Jan 25, 2027 AoE
  ([CFP](https://kdd2027.kdd.org/research-track-call-for-papers/#january_cycle)). Snapshot renamed to
  `paper/distributed_spo_gbt_kdd27`. "KDD28" elsewhere (here, `kdd28_*` profiles and suites, `benchmarks/results/kdd28/`) is a
  legacy name for this same paper. Never rename those IDs.
  The MCP (Claude Desktop only) is text-only: figures go in as pgfplots `.tex`. Prefer `write_section`
  for prose edits. Without it, edit the repo snapshot and tell the user which files changed.
  `table_*.tex` come from `benchmarks/src/utils/make_paper_accuracy_tables.py` — regenerate, never
  hand-edit. MacTeX at `/Library/TeX/texbin` (not on agent PATH); no poppler, so render pages with
  `pdfjam x.pdf 11 -o p11.pdf` + `qlmanage -t -s 2000 -o . p11.pdf`. The MCP clone in
  `~/.cache/overleaf-mcp/overleaf-<id>` is ahead of the repo snapshot (moved out of `/private/tmp` 2026-12-21: macOS's
  3-day tmp cleanup deleted clones' `.git/HEAD`; `TMPDIR` set in the Claude Desktop overleaf MCP entry).
- **Session notes** — append a dated summary (run, found, left open) to `ariel_notes/journal.md`;
  before a meeting, draft the agenda from it plus the board as a new Doc in the Drive folder.
- **User directives live in this file (2026-10-22).** Memory is per-account; append every standing rule
  the user states here, dated, in the same turn. Memory may mirror it; this file is the copy of record.

## Tooling

- **Intel performance skills are vendored (2026-10-23)** in `.claude/skills/` (`linux-perf`,
  `performance-patterns`, `phoronix-test-suite`). Use them for profiling/kernel work. Refresh with
  `bash .claude/skills/_vendor/sync_intel_skills.sh [ref]`; never hand-edit. Keep same-named
  `~/.claude/skills/` copies in sync or delete them (they override).
- **No Co-Authored-By trailer** (any Claude/Anthropic co-author line) in any commit, scripts included.
  It breaks the CLA on upstream PRs; overrides the harness template.
- **No "Generated with Claude Code" line (user directive, 2026-11-05)** in any PR body, issue or comment, overriding the
  harness template. PR bodies copy the user's style: "Hi Richard & Mathieu!", first-person casual, `### What broke` / `### Fix`.
- **Design decisions (2026-10-22):** after any major code change (kernel, finder, threading, data path,
  model semantics, measured numbers) end the report with a "Design decisions" list, one line each:
  the choice and the rejected alternative or preserved invariant, incl. measurement-method choices.
  Write it after the verifier pass.
- **Times in chat: US Eastern (2026-09-24)**, labelled EDT/EST (`TZ=America/New_York date`). Logs and
  CSVs stay UTC.
- **Work runs in the current session, agents only on request (user directive, 2026-11-05):** implement, test and
  verify here. Spawn a subagent only when the user explicitly asks for one. Supersedes the 2026-11-03 "Opus subagent
  implements" rule and the default per-bug verifier agent. Finish leftovers, never ask.

## Code rules

- **Model checks after every core-library change, any session model (user directive, 2026-11-19):** core =
  `yggdrasil_decision_forests/` and `examples/`. (1) Models should not change: run
  `benchmarks/src/utils/model_identity_check.sh <pre-change commit>` (7 same-seed arms, RF/GBT/DGBT, SPO and AA).
  Byte-identical or FAIL, reported first. (2) Models change on purpose, a new model path, or (1) failed: open the
  report with "⚠️ This change may change the underlying model, and there is no obvious reference available. Would you
  like to start a Fable-xhigh verifier?" and wait. That verifier compares against the closest reference and checks
  train/inference value parity. Procedure: `~/.claude/skills/verify/SKILL.md` "Model checks".

- **Refactorings get the Fable verifier (user directive, 2026-11-20):** renames and moves of code, scripts, files or dirs
  count as logic changes for the `verify` reviewer pass (still Fable high+ only). 2026-11-20's table rename silently broke
  `params/check_argv_equivalence.sh` paths. The brief greps old names/paths and runs `check_argv_equivalence.sh` + `check_layout.py`.
- **Always VQSort, never std::sort (2026-10-22).** Every hot-path sort uses `hwy::VQSort` on `K32V32` /
  `K64V64` packed pairs (as in `FindBestSplitFlatHighway`), new code included, so arms compare the
  method, not the sort. Before finishing a kernel change, grep the diff for `std::sort`.
- **SPO always uses BINARY projection weights (2026-10-12).** All learners, the distributed one included, default
  to BINARY through `decision_tree::SetDefaultHyperParameters` (training.cc ~4911, reached from
  distributed_gradient_boosted_trees.cc:332 via gradient_boosted_trees.cc:3687, and workers receive the defaulted
  config at distributed_gradient_boosted_trees.cc:1098). The harnesses pass `--sparse_oblique_weights BINARY`
  explicitly anyway. Never `CONTINUOUS`.
- **Hao's params are the SPO default for every new run (user directive, 2026-11-29):** profile `kdd28_hao`, P = F per node
  (exponent 1, max 1000, density 1.5, min 1, BINARY), single machine, distributed (split across workers) and ydf Python
  runs alike. AA is unaffected. Supersedes the YDF-default rules below (2026-11-03), which stay only to reproduce
  `kdd28_ydf` runs. **Oblique job cap removed (user directive, 2026-12-14, `3db9a005`):** jobs = min(T, P), no longer min(T, ceil(P/10)). GBT models
  at 2+ threads differ from earlier runs wherever ceil(P/10) < T (e.g. SPAA settings on HIGGS/SUSY).
- **SPO-GBT always runs P = F (user directive, 2026-12-18):** every SPO-GBT cell, SPAA paper included, uses the `*_fullproj`
  arms (`spaa27_experiments/arms.py` ARMS_GBT_FULLPROJ, exponent 1, max INT_MAX, density 1.5) or `kdd28_hao`. "SPAA settings"
  (exponent 0.5) are SPO-RF only. Missed 2026-12-14: a hand-written GBT thread sweep ran exponent 0.5 instead of the harness arm.
- **Superseded SPO-default rules (2026-10-24, 2026-11-03; superseded 2026-11-29 by Hao's params):** harness YDF proto defaults,
  the projection-budget defaults, the >10-projection gate fix and distributed P = min(F², 6000) apply only to reproduce `kdd28_ydf`
  runs. Text: `oblique_context/runs_and_datasets.md` "Superseded rules". Current harness facts: explicit flags are honoured, an
  SPO-only flag with another split type is a hard error, `--print_params_only` prints the effective config and exits.
- **Never silently ignore a flag (user directive, 2026-11-03):** a flag is honoured or the binary fails. Dead flags are bugs.
- **Unspecified parameters → library/driver defaults (2026-10-12).** Don't invent values; any
  non-default is named with its reason in the run report and held constant across arms.
  **Never P = sqrt(F) for GBT (2026-11-01).**

## Datasets (2026-09-04, 2026-09-21, 2026-10-22, 2026-10-24)

- Only **fully numeric, NaN-free** features. Massage, never drop rows/columns; report what changed.
- **NaNs → training-fold column mean** (test reuses it; all-NaN column → 0.0). Not YDF's in-training
  substitution.
  **Categorical NaN → training-fold most frequent category (user directive, 2026-11-29)**, as YDF GLOBAL_IMPUTATION
  (ties → alphabetically first). Only Diabetes130US and HR_Analytics changed. Rows on their older folds (mean code) warn
  as legacy and may differ from the SPAA paper numbers (`eval_suites.json` `legacy_note`, REPLICABILITY.md §K).
  **`output_gate.py` fails legacy-fold rows (user directive, 2026-11-29):** pre-change CSVs pass only through
  `output_gate_baseline.txt` (byte-pinned). Never baseline a new run. Rerun on current folds, then delete the line.
- **Categoricals → ordinal codes** (distinct values sorted alphabetically; bool 0/1; datetime epoch s),
  identical for every arm incl. XGBoost/LightGBM/CatBoost; no native categorical handling.
- **Multi-class/multi-label → majority-vs-rest:** label 1 iff the row's class (or one of its labels) is
  the most frequent class; ties → smaller value as string. Never train multi-class or pick a
  non-majority class silently. Two-class data: majority → 0.
- **HIGGS only at full size** (10.5M train / 500k test). **No slicing** of any real dataset to fit a budget
  (`head`/`tail` prefixes): pick a smaller whole dataset or generate a trunk
  (`benchmarks/src/distributed_spo_gbt/vertex_build/gen_trunk.py`).
- **Trunks have ≥256 columns** (signal lives on the first 256); shrink rows or trees instead.
- **No shipped test set → last 10 % of rows is test** (header on both). This split is not slicing.

## Benchmark runs

- **Single seed**; timing repeats are fine.
- **One training per cell gives both time and accuracy (2026-11-01):** the timed run trains with no
  in-training evaluation and saves the model (`--model_out_dir`); the accuracy run loads and evaluates it,
  training only if the model is missing. Training-defining evaluation (GBT early stopping) counts as training.
- **Sweeps loop datasets OUTER, parameters inner (2026-09-22):** the warm page cache is the only CSV cache.
- **Mask apt timers on every benchmark box (2026-09-24):** `sudo systemctl mask --now apt-daily.timer
  apt-daily-upgrade.timer`. A lone 2–5 % bump: check `journalctl` for apt, re-run the cell.
- **Never report post-processing inside a headline time.** RF timing runs `exit(0)` right after the
  timer; accuracy cells record `train_post_s` separately (details in `runs_and_datasets.md`).
- **Dynamic-histogram threshold:** AVX2 64-bin → 250; AVX-512 256-bin → 1000; scalar binner → 4600
  (VQSort exact) / 1350 (`--config=exact_std_sort`). **Always pass it explicitly for AVX-512 runs.**
- **Histogram ISA (2026-09-08):** 64 bins → AVX-2; 256 bins → AVX-512.
- **Regression** works but costs ~3× per tree; budget accordingly and never report a Random-only arm on
  regression without the Dynamic arm next to it.
- **Experiment outputs never in /tmp (2026-10-24):** logs, models, CSVs, binaries go to
  `ariel_notes/results/<date>_<topic>/` (gitignored) or tracked `benchmarks/results/...`; name the path
  in every run script and subagent brief. EC2 boxes auto-stop when idle (window per instance:
  `aws cloudwatch describe-alarms`), and a stop wipes `/tmp`.
- **Boxes run from git (user directive, 2026-11-23):** code is a git checkout at current `origin/main` (plus named
  uncommitted files), binaries are built from that commit. Never a copied code dir or old `bin/` from another study.
  Profile names (e.g. `kdd28_hao`) are parameter sets, not binaries.
  **Build on the run box, never copy binaries in (user directive, 2026-11-30):** a box without the toolchain gets it from
  `benchmarks/SETUP_FRESH_BOX.md` (`SKIP_DATASETS=1`). Vertex AI images are the only exception. Accuracy-only runs keep
  SMT and turbo on (`SKIP_SMT=1`).
- **Always use the harness (user directive, 2026-11-29):** every experiment runs through the harness: binaries
  (`train_oblique_forest`, `train_distributed_gbt`) built from this fork at the run's commit, a `kdd28_params.json` profile
  checked per cell (`drift.sh` / `check-effective`), the eval-suite check, stamped CSVs and the output gate. Never hand-write
  a training loop around another library (e.g. PyPI `ydf`) to work around a missing harness feature: stop, tell the user,
  and extend the harness (core change → model identity check). When the harness refuses or fails a cell, report it and
  discuss it with the user. Never bypass it (`ALLOW_DRIFT`, `--allow_nan_features`) without their OK.
- **Python `ydf` is built from this fork, never pip (user directive, 2026-11-29):** a run that needs the Python package
  (the harness trains native CATEGORICAL since 2026-11-29: `train_oblique_forest --categorical_columns`) builds the wheel from this repo at the run's commit
  (`yggdrasil_decision_forests/port/python/tools/`). PyPI `ydf` is upstream Google YDF without the fork's changes, and it
  carries the same version string (0.16.1), so check the origin: `ydf-*.dist-info/direct_url.json` absent = installed from
  an index. If a pip wheel is used or found, open the report with "⚠️ PIP YDF USED: upstream wheel, not this fork" and say
  it in the run README. Found 2026-11-29: tab:ordinal-vs-native's run (`runs/2026-11-29_categorical_handling_...`) used
  the PyPI wheel (`~/ydf016_venv` on the box).
- **Efficiency reviews of EC2 runs over 1 h (user directive, 2026-12-01, marks extended 2026-12-03):** before launching an EC2
  experiment, then at 20 min, 1 h, 3 h, 10 h and 1 day after launch, spawn an Opus agent at high effort (standing exception to
  "agents only on request") to look for inefficiencies (idle CPU, RAM-budget throttling, scheduling, duplicate cells) and whether
  a different instance type, or a mix, would be faster, cheaper or both. Pre-launch: give it the cell list, measured per-cell
  time/RSS from earlier runs, the planned boxes and budgets. After launch: box stats, per-cell RSS/time, queue sizes. Always
  on-demand prices. Skip marks after the run ends. The running agent acts on findings it agrees
  with (restarts, type switches, more boxes) without waiting, since the user may be away overnight. "ariel" boxes only, stop never
  terminate. Report the change and its cost/time trade-off afterward.
  **Scope (user directive, 2026-12-04): every EC2 run whose runtime exceeds 1 h, however small it is judged** (e.g. 5 jobs on one
  box). A run that turns out longer than 1 h gets every mark it has not passed yet. Never skip a mark by judging the run's size.
  **When to act on a suggestion (user directive, 2026-12-04):** estimates are on-demand, over the rest of the run, lost progress
  counted. A suggestion qualifies if it (a) saves >= $100, or (b) finishes sooner and either saves money or costs <= $100 more.
  Even then the running agent may skip it when, in its own judgement, the restart hassle or risk is not worth the gain. Report
  every suggestion, acted on or not, with the reason.
  **Cost of distributed cells is not train_s x threads (measured 2026-11-30):** CPU per cell barely grows with W (Mac, 100-tree
  trunk cell: W = 4 41.5 CPU-s, W = 32 82 CPU-s, waiting workers block), so that formula overstates W = 16 and W = 32. Estimate from
  measured CPU-s or cells/min instead (`ariel_notes/results/2026-11-30_mt_worker_cpu_load_probe_w4_vs_w32_trunk/advisor/`).
- **⚠️ Warn before unequal comparisons (user directive, 2026-12-29):** when an experiment is about to run whose arms differ in more
  than the thing being compared (loop, build, box, date, flags), the pre-launch message opens with a yellow warning icon: "⚠️ Unequal
  comparison: ...", what the run cannot show because of it, and the cheapest fair alternative with its cost. Never as a closing caveat.
  Origin: 2026-12-28, ~$73 on vectorized Equal Width with a split loop vs Vec. Random without it.
- **Memory-fit tests: largest dataset first (user directive, 2026-12-11):** when a run checks whether cells fit in RAM, run the
  most memory-hungry dataset first. Run the smaller ones only if it OOMs (if the largest fits, the smaller ones do too).
- **Runs over $200 need the user's OK (user directive, 2026-12-10):** before launching any proposed run (EC2, Vertex, any
  paid compute), estimate its total on-demand cost (all boxes, whole run, setup included). Over $200: stop, show the estimate
  and its basis, and wait for an explicit yes. Applies also when a running job's projected total crosses $200 (efficiency-review
  switches included). Under $200: proceed.
- **Agents may start EC2 instances on their own and must stop them when the job is done (2026-11-02):**
  `aws ec2 stop-instances --instance-ids <id>` (stop, never terminate; "ariel" boxes only) after mirroring the
  results off. Auto-stop is a backstop, not the plan.
  **Only instances with "ariel" in the Name tag, ever (user directive, 2026-11-06):** never start another box in the
  shared account, GPU boxes included. If a different machine type is needed, launch a new instance named `ariel-...`.
  **No run state in Name tags (user directive, 2026-11-06):** never prefix "stopped:" or similar. The console shows state.
  **Renamed boxes get their original name back (user directive, 2026-12-11):** a box renamed for an experiment returns to
  its original Name tag (e.g. `ariel-ydf-1`) when the experiment is done, before it is stopped. Note the original name in the
  run README when renaming. Docs and memory name a box by its original name plus instance id.
  **Busy box: find its owner first (user directive, 2026-12-11):** before using, stopping or retyping a running box, check it is
  idle (load, training processes, tmux sessions). If not idle, find which agent or session uses it (ListAgents /
  list_sessions, the process argv and run dir, tmux names, run READMEs) and whether it is measuring runtime. Timing is
  sensitive: never add load to a box with a timing run in progress. Tell the user who is on it and ask before touching it.
- **KDD28 runs source a named profile (2026-11-03)** from `benchmarks/src/distributed_spo_gbt/params/kdd28_params.json`.
  A deviation happens only through a named override (sub-profile) that lands in the arm label, the CSV row's `profile`
  column and the float's footnote. Generators refuse unstamped drift (exit 2). Scripts pre-flight with
  `--print_params_only` and stop at the first drifted cell (exit 2). `ALLOW_DRIFT=1` warns and stamps
  `profile!drift`, which generators refuse. After editing a run script, run `params/check_argv_equivalence.sh`
  (goldens in `params/golden/`, `--update` after an intended argv change, `REAL=1` checks real binaries).
- **CC18 arms (b) and (c) stay (2026-11-03):** old-harness comparison arms, never drop them.
- **Comparable KDD28 accuracy tables share eval suite `kdd28_tabarena33` (2026-11-04)**, the SPAA paper eval
  (`params/eval_suites.json`). The harness stops (exit 2, `STOP eval-suite:`) on dataset, fold,
  file-hash, metric, validation or early-stopping mismatch, generators also on missing datasets/folds (since 2026-11-05).
  Check: `params.py check-eval <csv>`. REPLICABILITY.md §K.
- **Main and appendix tiers, no off-paper (user directive, 2026-11-29):** the paper is the user's notebook, so every float
  runs every check. `--off_paper` is removed. Main-body floats read their exact suite and profile only. Appendix floats are
  for experiments (categorical handling, new datasets): they may read rows on registered fold transforms
  (`params/transforms.py`, stamp `<suite>~<transform>`, source folds still hash-checked) and new datasets through their own
  registered suite (`"tier": "appendix"`). A settled experiment changes the suite/profile and the main body reruns.
- **Eval names (user directive, 2026-11-04):** call the existing 33-dataset suite (`kdd28_tabarena33`) the
  "SPAA paper eval" and the new >100-column suite the "wide dataset eval", in chat and docs. Never rename
  `kdd28_tabarena33` in code or data. The wide suite ID is `kdd28_wide_datasets`, rebuilt on any machine by one
  download-and-process script.
  **Wide means F ≥ 100 features (user directive, 2026-11-04):** exactly 100 counts, after ID columns are removed.
  **Epsilon = the Vertex AI files (user directive, 2026-11-04):** `gs://ariel_ydf_bucket/big/EPSILON/epsilon_normalized_train.csv`
  (400k) + `epsilon_test_100k.csv`. Never the OpenML Epsilon (data id 45575, 500k merged), dropped from `kdd28_wide_datasets`.

## Distributed GBT

- **KDD28 accuracy tables run in-process on EC2 (user decision, 2026-11-03):** distributed accuracy arms of
  tab:dist-accuracy, tab:column-replication, tab:cross-network use MULTI_THREAD workers on `ariel-ydf-1`
  (i-0f90f7764082bf21a, named `ariel-dist-accuracy-1` 2026-11-03 to 2026-11-04). Timing stays Vertex only. Same-seed reruns are bit-identical for RF. GBT, single
  or distributed, also needs the same thread count (tested 2026-11-03, 2026-11-19).
- **Accuracy runs may shard over several EC2 boxes (user directive, 2026-11-20):** accuracy is identical across AWS
  instance types with the same Linux and compiler (user-tested). After the smoke test, split big queues over several
  "ariel" boxes (same binaries, same thread counts).
- **Column replication: W = 16 only (user directive, 2026-11-30).** Every set and arm (random, prior_model_gain,
  column_correlation) has r = 0.01, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1 (2026-12-07).
  **Default for new datasets (user directive, 2026-12-09):** `kdd28_hao.colrep_w16_r0_to_100pct` (random) and
  `colrep_<strategy>_w16_r0_to_100pct` (placement), driver `--colrep_grid w16_r0_to_100pct`. Placement skips r = 1: it equals
  random r = 1 (measured 1392 of 1392), selectors take that cell. prostate placement has seed 1 only (cost). Older grids
  (2026-11-21 every-W, 2026-11-30 r <= 0.25) only reproduce recorded runs: `runs_and_datasets.md` "Superseded rules".
- **Real distributed numbers come only from Vertex AI CustomJobs (2026-10-25).** The in-process driver
  `examples/train_distributed_gbt` and `run_dgbt*.sh` / `run_barrier_cell.sh` are smoke tests only;
  never report them as distributed.
- **Vertex machine type `n2-highmem-4`, manager = worker (2026-10-29).** One type per comparison; never
  mix. Threads = YDF default. **Warn the user before anything changes the machine type.** N2 quota in
  us-east1 = 96 vCPUs (4 W=4 jobs at once).
  That quota is GCP Vertex only (user correction, 2026-11-05). AWS us-east-1 allows 2208 On-Demand Standard vCPUs (5 c8i.metal-96xl).
- **Threads = harness defaults, never revisit (user directive, 2026-11-05):** distributed `--num_threads` 6 per worker =
  YDF's proto default (`abstract_learner.proto:46`, `train_distributed_gbt.cc:95`). Single machine `-1` = all hardware threads
  (`train_oblique_forest.cc:1372`). Exception: §J accuracy reruns keep 4 single / 2 per worker for comparability, since the
  thread count changes GBT models (evidence: `distributed_spo_gbt/REPLICABILITY.md` §J).
- **No "70 % of RAM = OOM" rule (2026-10-25):** a cell is OOM only when a worker was actually killed.
- **Checkpoints off in every harness (2026-10-29)** (`train.py`, `train_cells.py`, `train_distributed_gbt.cc`):
  checkpoint I/O falls inside `tree_training_s`. Never mix with pre-2026-10-29 cells.
- **In-node SPO parallelism is dropped** for the sqrt(F) regime; don't revive it unless P ≫ threads.
- **No early stopping anywhere (2026-11-03):** the distributed learner has none (distributed_gradient_boosted_trees.cc:633),
  so every accuracy arm, single or distributed, runs YDF defaults with `--validation_set_ratio 0 --early_stopping NONE`,
  all 300 trees on the full training set. The footnote says so.

## Results and branches

- **What agents may commit (user directive, 2026-12-21):** results, paper changes and new code written for an
  experiment (run scripts, generators, microbenchmarks) commit without asking, when the agent judges them ready.
  Paper changes = generated bodies, figures and agent-added floats, never the user's prose or captions ("Never
  change the user's paper text" below). Changes to existing code need the user's approval before committing.
  Existing code = any already-committed source file: library (`yggdrasil_decision_forests/`, `examples/`), harness,
  run scripts and generators alike. Deleting committed files and editing CLAUDE.md or memory also need approval.
  Stage only your own changes, never another session's (`git add <path>`, never `-A` or `.`).
- **Study results live on their branch (2026-10-29, narrowed 2026-12-21):** results that require library code
  changes commit on the study branch, with that code and their generators. Other results commit on `main`.
  `main` holds merged code, paper snapshots and the `REPLICABILITY.md` files
  (`benchmarks/src/{distributed_spo_gbt,spaa27_experiments}/REPLICABILITY.md`) giving branch @ commit, results path and GCS cells.
  **Never delete a branch they point to** (`column-replication`, `cross-worker-col-comms`).
- **Paper sources always land in the local repo (2026-10-26):** raw cells, generator and `_body.tex`, even
  when made over ssh; copy them back in the same session. An Overleaf body is not a copy.
- **No table or section numbers in names (user directive, 2026-11-04):** result dirs, files, profile names and docs
  refer to floats by their LaTeX label (e.g. `dist-accuracy`), never by number (`table8`), because numbers change
  with every paper edit.
- **Descriptive run and result names (user directive, 2026-11-21):** a run or result dir name says what it holds (task
  type, suite, profile, what is compared), e.g. `2026-11-20_tabarena_multiclass_and_regression_ydf_hao_5seeds`. Never
  vague words like `extra`, `misc`, `new`, `more`, `v2`. Bad example: `runs/2026-11-20_extra_datasets` (renamed 2026-11-21 to `runs/2026-11-20_regression_multiclass_tabarena_tabred`).

## Paper rules

- **Never change the user's paper text (2026-09-09, tightened 2026-10-26):** prose, existing captions,
  `\Description`, `\TODO{}`, float environments. Agents regenerate generated bodies/`.dat` files and remove
  agent-added blocks when told; a proposed sentence goes in chat, never in Overleaf. Say this in every
  paper-session brief. New floats get a caption in the paper's style (below).
- **Appendix results: no rerun unless asked (2026-11-01).** When a fix invalidates results, rerun main-body
  items only; list stale appendix items and ask.
- **Generators emit only the body (2026-10-24):** `tables/<name>_body.tex` (`tabular` only) or a pgfplots
  `.dat`; environment, `\caption`, `\Description`, `\label` are hand-owned. Forward-only: SPAA27's legacy
  caption-emitting generators stay; before re-running one, `git pull` the MCP clone and copy the live
  caption wording into the script. Never rebuild a caption from the repo snapshot or memory. KDD28 is fully
  migrated.
- **Compile the Overleaf clone before every push (2026-10-22):** `git pull` the MCP clone, copy to the
  scratchpad, apply the change, `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex`; push
  only on rc=0. The repo snapshot is not a test. Binaries (PDFs) go up via `git push origin main` from
  the clone, not by asking the user.
- **Check page layout (2026-10-26):** after adding/moving a float or section, render the pages and map
  labels via `main.aux`: floats on or right after their section's page, no half-empty pages, no stranded
  headings. To pin a figure*/table* by its heading use `\twocolumn[{\floatblock ...}]` with a minipage +
  `\captionsetup{type=...}` (KDD28 preamble defines `\floatblock`).
- **Caption style (2026-10-29, 2026-11-03):** copy the user's captions; conciseness is key (short fragments, no restated setup). KDD28: one short sentence, then
  `\Description`, `\label`, and a setup footnote `\par\smallskip\raggedright\footnotesize <notes>`.
- **No machine specs in captions (2026-09-18)** (CPU, threads, trees, instance type); the setup section has them.
- **Dataset list = the SPO vs AA tables (user directive, 2026-12-01):** tab:all-datasets is dropped.
  tab:accuracy-spo-vs-aa-single-machine (split out of tab:accuracy-hao-vs-ydf-params-single-machine 2026-12-05, one page,
  two halves) lists every dataset used plus a subset of those screened.
  TabReD 40k rows are the HF mirror's chronological prefix (`danil-e/harbor-datasets-tabred`), not our truncation.
- **Accuracy tables always show dataset shapes (user directive, 2026-11-04):** "Name (rows, cols)" after every
  dataset. `make_paper_tables.py` always does it and fails if a dataset has no shape.
- **Figures wait for final tables (2026-09-09):** regenerate tables only while numbers are in flux; one
  figure pass at the end.

@oblique_context/OBLIQUE_CONTEXT.md

## No speculation: "why" claims need an empirical basis (user directive, 2026-11-01)

Every claim explaining why something is so (accuracy tie, speedup, bug mechanism) cites measured evidence (a run,
cell, counter, diff, or traced code path). Without it, label the claim "hypothesis, untested" and name the experiment
that would test it. Back-of-envelope estimates are hypotheses until checked. Subagent briefs must demand the same labels.
**Test hypotheses without asking (2026-11-01):** if a hypothesis can be tested with local runs or builds, run the test in the
same turn and report the result instead of offering to test it.

## No semicolons in prose (user directive, 2026-11-01)

Never use ";" in text written for the user. Split the clauses into separate sentences ending in "." and reword them so
each reads naturally. Code, commands and quoted file contents are exempt.

## Long-running scripts: backoff checks, at least hourly (user directive, 2026-11-05, backoff 2026-11-30)

Background shell jobs, waiter loops and remote queues (EC2 tmux, Vertex) get checks on a backoff after launch: about
+2, +5, +10, +20 and +40 min, then every 1 h until done (never less often than hourly). Each check is a log tail, CSV rows
and box state (CPU, RAM, processes alive). Fix or rerun on the spot. A silent waiter is not proof it works (2026-11-04: a
broken waiter spun all night, the box auto-stopped. 2026-11-30: an OOM killed the whole trunk colrep queue 1 min after
launch, unseen for 20 min). Agents stay unpolled (below).

## Agents: spawn, then wait for the notification (user directive, 2026-11-03)

Never poll or watch a running subagent or session (no status checks, wakeups, tails or progress reads). Spawn it,
end the turn, and act only when the harness reports it complete or failed. Saves usage.
