```
                ┌──────────────── SESSION START ────────────────┐
                │ settings.json ─ hook ─► i-have-adhd            │
                │ ~/.claude/CLAUDE.md   repo CLAUDE.md           │
                │ OBLIQUE_CONTEXT.md ──► shards (on demand)      │
                │ MEMORY.md (auto) ◄─┐  .claude/memory (repo)    │
                └────────────────────┼───────────────────────────┘
                                     │ monthly-memory-audit
                                     │   └► memory-audit skill ─► claude-jhu-api
                                     ▼
 ┌────────── AGENT ──────────┐   skills: verify · verify-speedup · linux-perf
 │ Fable/Opus session         │──►       performance-patterns · phoronix
 │ subagents (on request,     │   MCP: overleaf · Drive · Docs
 │  Opus efficiency reviews)  │
 └────────────┬───────────────┘
              │ launches
              ▼
 ┌──────────────────────────── HARNESS ───────────────────────────────┐
 │ ┌─ PRE-RUN CHECKS ────────────────────────────────────────────┐    │
 │ │ kdd28_params.json ─► drift.sh / check-effective ─┐          │    │
 │ │ eval_suites.json + manifests.sha256 ─► check-eval├─► STOP   │    │
 │ │ dataset_lists.json · transforms.py · prep_check ─┘   exit 2 │    │
 │ └─────────────────────────────────────────────────────────────┘    │
 │ run script ─► check_argv_equivalence ◄─ golden/                    │
 │            ─► --print_params_only                                  │
 │                         │                                          │
 │   build on box (SETUP_FRESH_BOX) ─► train_oblique_forest           │
 │                                     train_distributed_gbt          │
 │                                     ydf wheel (fork only)          │
 │                         │                                          │
 │          ┌──────────────┼──────────────┐                           │
 │       EC2 (ariel-*)   Vertex AI     local smoke                    │
 │          └──────────────┼──────────────┘                           │
 │                         ▼                                          │
 │            stamped CSV (profile, suite)                            │
 │                         ▼                                          │
 │ ┌─ PRE-PAPER CHECK HOOKS ─────────────────────────────────────┐    │
 │ │ output_gate.py ◄─ output_gate_baseline.txt                  │    │
 │ │ fails unstamped/drifted/pip-ydf CSVs + unchecked generators │    │
 │ └─────────────────────────────────────────────────────────────┘    │
 └─────────────────────────┬──────────────────────────────────────────┘
                           ▼
 results/kdd28/runs ─► make_paper_tables ─► *_body.tex ─► Overleaf clone
        │                                                  (latexmk, push)
        └► REPLICABILITY.md · journal.md · Drive Results/

 core-lib change ─► model_identity_check.sh ─► byte-identical | ⚠️ verifier
```
