#!/usr/bin/env python3
"""Queue for the HIGGS/SUSY/YouTube-8M rule-F runs (2026-12-01, copy of runs/2026-11-30_beyondarena_candidates_spo_vs_aa_hao/run_queue.py): one run_kdd28_ydf_ec2.py job per (dataset, profile, seed),
started once the dataset's folds are built (data/build/<name>.sha256 exists), under a CPU and RAM budget.
SPO = kdd28_hao.distacc_single_spo, AA = kdd28_ydf.distacc_single_aa (reg: --task regression), seeds 1-5, 4 threads.
Usage (run dir on the box): python3 run_queue.py <dataset>... | --jobs FILE [--cpus 376] [--mem_gb 640] [--git C --machine M]"""
import argparse
import glob
import json
import os
import subprocess
import time

B = os.path.dirname(os.path.abspath(__file__))
DRV = "benchmarks/src/distributed_spo_gbt/accuracy_multi_thread/run_kdd28_ydf_ec2.py"
SHA = "benchmarks/data/kdd28_higgs_susy_youtube8m_manifest.sha256"


def meta(n):
  return json.load(open(f"{B}/data/build/{n}/folds/{n}/meta.json"))


def job_cost(n):
  """(CPU slots, RAM GB) of one job = all folds of one (dataset, profile, seed). RAM per cell ~1.2x the train floats
  (probes 2026-11-23: RSS 17 GB delivery_eta_full, 20 GB pascal_fd, 1.1x their float32 size) + 1 GB."""
  m = meta(n)
  k = 1 if m["n_train"] is not None else 5
  rows_tr = m["n_train"] if m["n_train"] is not None else m["rows"] * 0.8
  return 4 * k, k * (rows_tr * m["features"] * 4 * 1.2 / 1e9 + 1)


def merge_sha():
  lines = sorted({l for f in glob.glob(f"{B}/data/build/*.sha256") for l in open(f) if l.strip()}, key=lambda l: l.split()[1])
  open(f"{B}/code/{SHA}", "w").writelines(lines)


def launch(n, prof, seed):
  m = meta(n)
  reg = m["task"] == "regression"
  tf = f"{B}/data/tf/{n}"
  os.makedirs(tf, exist_ok=True)
  if not os.path.islink(f"{tf}/{n}"):
    os.symlink(f"{B}/data/build/{n}/folds/{n}", f"{tf}/{n}")
  arm = "SPO" if prof == "kdd28_hao" else "AA"
  out = f"{B}/cells/{prof}/seed{seed}/{n}"
  cpus, _ = job_cost(n)
  argv = ["python3", DRV, "--out", out, "--profile", prof, "--seed", str(seed), "--tab_folds", tf,
          "--eval_suite", "kdd28_higgs_susy_youtube8m", "--bin_dir", f"{B}/bin", "--single_threads", "4",
          "--worker_threads", "2", "--git", A.git, "--machine", A.machine, "--cpus", str(cpus)]
  argv += ["--tables", "reg", "--reg_arms", arm] if reg else ["--tables", "distacc_stamped", "--single_axes", arm, "--dist_axes="]
  log = open(f"{B}/logs/q_{n}__{prof}__s{seed}.log", "a")
  # own session: a queue restart (tmux window closing) must not hang up running drivers (lost 32 jobs 2026-11-23)
  return subprocess.Popen(argv, cwd=f"{B}/code", stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def mem_available_gb():
  for l in open("/proc/meminfo"):
    if l.startswith("MemAvailable:"):
      return int(l.split()[1]) / 1e6
  return 0.0


class Adopted:
  """A driver started by an earlier queue process (restart without duplicates): polled by pid."""

  def __init__(self, pid):
    self.pid, self.returncode = pid, None

  def poll(self):
    try:
      os.kill(self.pid, 0)
      return None
    except ProcessLookupError:
      self.returncode = "adopted"
      return self.returncode


def adopt():
  """(dataset, profile, seed) -> pid of run_kdd28_ydf_ec2.py drivers already running for this run dir."""
  out = {}
  for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
      args = open(f"/proc/{pid}/cmdline").read().split("\0")
    except OSError:
      continue
    if any(x.endswith("run_kdd28_ydf_ec2.py") for x in args) and "--out" in args:
      o = args[args.index("--out") + 1]
      if o.startswith(f"{B}/cells/"):
        prof, seed, n = o[len(f"{B}/cells/"):].split("/")
        out[(n, prof, int(seed[4:]))] = int(pid)
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("datasets", nargs="*")
  ap.add_argument("--jobs", help="file of 'dataset profile seed' lines, run in file order instead of datasets x profiles x seeds"
                  " (2026-11-30: queue split over two boxes)")
  ap.add_argument("--cpus", type=int, default=376)
  ap.add_argument("--mem_gb", type=float, default=640)
  ap.add_argument("--reserve_gb", type=float, default=60, help="keep this much MemAvailable after admitting a job "
                  "(fold builds run outside the queue's own estimate; OOM 2026-11-23)")
  ap.add_argument("--git", required=True, help="commit the bin/ binaries were built from")
  ap.add_argument("--machine", default="c8i.96xlarge")
  global A
  a = A = ap.parse_args()
  todo = [(n, p, s) for n in a.datasets for s in (1, 2, 3, 4, 5) for p in ("kdd28_hao", "kdd28_ydf")]
  if a.jobs:
    todo = [(l.split()[0], l.split()[1], int(l.split()[2])) for l in open(a.jobs) if l.strip()]
  running, cpu, mem, started = {}, 0, 0.0, {}
  for j, pid in adopt().items():
    if j in todo:
      c, g = job_cost(j[0])
      running[j] = (Adopted(pid), c, g)
      cpu, mem = cpu + c, mem + g
      todo.remove(j)
      print(time.strftime("%FT%TZ", time.gmtime()), "ADOPT", *j, f"pid={pid} cpu={cpu} mem={mem:.0f}GB", flush=True)
  while todo or running:
    for j, (pr, c, g) in list(running.items()):
      if pr.poll() is not None:
        print(time.strftime("%FT%TZ", time.gmtime()), "END", *j, "rc", pr.returncode, flush=True)
        del running[j]
        cpu, mem = cpu - c, mem - g
    for j in list(todo):
      n = j[0]
      if not os.path.isfile(f"{B}/data/build/{n}.sha256"):
        continue  # folds not built yet
      c, g = job_cost(n)
      loading = sum(rg for jj, (_, _, rg) in running.items() if time.time() - started.get(jj, 0) < 900)
      try:  # prep_gated.sh raises the reserve to a pending fold build's gate (run dir file queue_reserve_gb)
        reserve = float(open(f"{B}/queue_reserve_gb").read())
      except (OSError, ValueError):
        reserve = a.reserve_gb
      if running and (cpu + c > a.cpus or mem + g > a.mem_gb or mem_available_gb() - loading - g < reserve):
        continue  # jobs < 15 min old may not have loaded their data yet: their estimate counts as still to come
      merge_sha()
      running[j] = (launch(*j), c, g)
      started[j] = time.time()
      cpu, mem = cpu + c, mem + g
      todo.remove(j)
      print(time.strftime("%FT%TZ", time.gmtime()), "START", *j, f"cpu={cpu} mem={mem:.0f}GB", flush=True)
    time.sleep(30)
  print("QUEUE_DONE", time.strftime("%FT%TZ", time.gmtime()), flush=True)


if __name__ == "__main__":
  main()
