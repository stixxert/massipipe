#!/usr/bin/env python3
"""Does the memory-map stage's peak depend on how much memory the machine has?

The 50-cell stage matrix measured peak resident memory on a box with RAM to spare.
On such a box the kernel has no reason to reclaim the mapped input, so the record
2x-the-cube peak is a measurement of *code times machine state*, not a property of
the code. That is the weakness this experiment removes: each cell runs inside a
cgroup v2 with a fixed ``memory.max``, so the amount of memory available is set by
the experiment rather than by whatever else the machine happens to be doing.

Five hypotheses are recorded before the run, because H4 and H5 decide how the
memory figure may be read at all:

  H1  The anonymous peak is invariant to the budget. What a stage must keep is
      decided by the code, not by the machine.
  H2  The mapped input's residency falls as the budget tightens: ``file_mapped``
      and peak resident memory decline toward the anonymous floor.
  H3  Time rises with refault volume, and the stage still completes at a budget
      just above the anonymous requirement.
  H4  CPU contention changes time, not peak memory.
  H5  With swap allowed inside the cgroup, the anonymous half is paged out and the
      peak falls below the 2x the stage matrix reports. Therefore every cell sets
      ``memory.swap.max=0`` and the host's swap state is recorded with the row: a
      peak measured on a swapping machine is not comparable with one measured on a
      non-swapping machine.

The workload is not reimplemented here. ``bench_stage.run_cell`` is imported and
called unchanged, so a cell is byte-identical to the matrix it hardens and the two
datasets stay comparable.

Usage
    python bench_memory_budget.py setup                      # once, needs sudo
    python bench_memory_budget.py cell memmap 2.0 hot 1      # one cell, prints JSON
    python bench_memory_budget.py run 3                      # driver, exactly 3 reps
    python bench_memory_budget.py run 3 --load 8             # + CPU-contention arm

    HSI_DATA=~/hsibench-data   (the cube lives in max_f32_bip)

Never point HSI_DATA at a tmpfs: on Linux, tmpfs pages are charged as anonymous, so
a mapped tmpfs cube cannot be reclaimed and the budget sweep would measure nothing.
"""

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bench_stage as bs  # noqa: E402  (path set above)

# The cube geometry lives in bench_stage; these let a pre-flight run use a smaller
# cube (and a cgroup budget scaled to it) without editing either script.
for _var, _attr in (("HSI_LINES", "LINES"), ("HSI_SAMPLES", "SAMPLES"),
                    ("HSI_BANDS", "BANDS")):
    if _var in os.environ:
        setattr(bs, _attr, int(os.environ[_var]))

CGROUP_ROOT = "/sys/fs/cgroup/hsibench"
CUBE_BYTES = bs.LINES * bs.SAMPLES * bs.BANDS * bs.ITEMSIZE
OUT = os.environ.get("HSI_OUT",
                     os.path.normpath(os.path.join(HERE, os.pardir, "raw",
                                                   "memory-budget.jsonl")))

# Budget levels as a multiple of the cube on disk. "max" is the uncapped control.
BUDGETS = tuple(os.environ["HSI_BUDGETS"].split(",")) if os.environ.get("HSI_BUDGETS") \
    else ("max", 3.0, 2.5, 2.0, 1.5, 1.25, 1.1)
CONFIGS = ("memmap", "spectral", "rasterio", "rasterio-64", "rasterio-1000")
# A narrowed matrix must be possible without editing the file, so a smoke test can
# run in a minute and the full sweep can be resumed where a timeout cut it off.
if os.environ.get("HSI_CONFIGS"):
    CONFIGS = tuple(os.environ["HSI_CONFIGS"].split(","))
POLL_S = 0.2


# --------------------------------------------------------------------------- #
# cgroup plumbing
# --------------------------------------------------------------------------- #
def _sudo(cmd):
    """Run a shell command as root, quietly, and fail loudly with its stderr."""
    r = subprocess.run(["sudo", "-n", "sh", "-c", cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"sudo failed: {cmd}\n{r.stderr.strip()}")
    return r.stdout


def setup():
    """Create one delegated parent cgroup for the whole run.

    Delegating once and chowning it to the invoking user means the per-cell
    cgroups are created without sudo, so no cell can be blamed on a privilege
    delay, and the parent cgroup is never a place processes run directly (the
    kernel forbids that while controllers are delegated to children).
    """
    uid, gid = os.getuid(), os.getgid()
    # The controller has to be delegated twice: enabling it at the root gives the
    # delegated parent its own memory.* files, and enabling it *inside* that parent
    # is what gives each per-cell child its memory.max. Enabling only the first is
    # the trap -- the cell directory then exists with no way to cap anything.
    _sudo(
        f"mkdir -p {CGROUP_ROOT} && "
        f"grep -qw memory /sys/fs/cgroup/cgroup.subtree_control || "
        f"echo '+memory' > /sys/fs/cgroup/cgroup.subtree_control; "
        f"echo '+memory' > {CGROUP_ROOT}/cgroup.subtree_control; "
        f"chown {uid}:{gid} {CGROUP_ROOT}"
    )
    have = os.listdir(CGROUP_ROOT)
    missing = [f for f in ("memory.max", "memory.peak", "memory.swap.max") if f not in have]
    if missing:
        raise SystemExit(f"memory controller not delegated, missing: {missing}")
    print(f"parent cgroup ready: {CGROUP_ROOT}")
    print(f"cube {CUBE_BYTES / 1e9:.2f} GB   budgets: "
          + ", ".join("uncapped" if b == "max" else f"{b}x" for b in BUDGETS))


def _read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except (FileNotFoundError, ProcessLookupError):
        return default


def _stat(cg):
    """memory.stat as a dict of ints; the fields this experiment reads."""
    want = ("anon", "file", "file_mapped", "pgscan", "pgsteal",
            "workingset_refault_file", "workingset_activate_file")
    out = {}
    for line in (_read(os.path.join(cg, "memory.stat"), "") or "").splitlines():
        key, _, val = line.partition(" ")
        if key in want:
            out[key] = int(val)
    return out


def _events(cg):
    out = {}
    for line in (_read(os.path.join(cg, "memory.events"), "") or "").splitlines():
        key, _, val = line.partition(" ")
        out[key] = int(val)
    return out


def host_state():
    """Why this matters: 7/7 GB of swap was in use on the benchmark box during
    earlier runs, and a swapping machine pages out the anonymous half."""
    info = {}
    for line in open("/proc/meminfo"):
        key = line.split(":")[0]
        if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Dirty"):
            info[key] = round(int(line.split()[1]) / 1024, 1)
    try:
        info["loadavg"] = around = round(os.getloadavg()[0], 2)
    except OSError:
        pass
    return info


# --------------------------------------------------------------------------- #
# the cell
# --------------------------------------------------------------------------- #
def work(config, cache, rep, cg=None):
    """Child side: join the cell cgroup ourselves, then wait for the go signal.

    The handshake is the point: the cap must be in force *before* the first
    allocation of the workload. A process moved in after it had already allocated
    would be charged for that memory at once, inside a cell whose only purpose is
    to control exactly that.
    """
    sys.stdin.readline()
    row = bs.run_cell(config, cache, rep)
    sys.stdout.write(json.dumps(row) + "\n")
    sys.stdout.flush()


def cell(config, budget_x, cache, rep, load_cores=0):
    """Parent side: create a cgroup, cap it, run one cell inside it, collect."""
    tag = f"{config}_{budget_x}_{cache}_{rep}"
    cg = os.path.join(CGROUP_ROOT, tag)
    if os.path.isdir(cg):
        _rmdir(cg)
    _mkcell(cg, tag)

    budget_bytes = None if budget_x == "max" else int(budget_x * CUBE_BYTES)
    if budget_bytes is None:
        _write(os.path.join(cg, "memory.max"), "max")
    else:
        _write(os.path.join(cg, "memory.max"), str(budget_bytes))
    # H5: no swap inside the cell, so a lower peak can only come from reclaiming
    # file pages. Swap state of the host is still recorded, because it decides
    # whether *other* measurements on that machine are comparable.
    _write(os.path.join(cg, "memory.swap.max"), "0")
    _write(os.path.join(cg, "memory.oom.group"), "1")

    env = dict(os.environ)
    child = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "work", config, cache, str(rep), cg],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env,
    )
    # Moving the child needs root: an unprivileged process can neither write the
    # destination of another process nor the root cgroup.procs it is leaving. One
    # sudo call, before the gate opens, so it never lands inside a measurement.
    _sudo(f"echo {child.pid} > {os.path.join(cg, 'cgroup.procs')}")
    child.stdin.write("go\n")
    child.stdin.flush()

    # memory.stat is reset the moment the cgroup empties, so every quantity that
    # is not a kernel high-water mark has to be sampled while the child runs.
    trace = []
    t0 = time.perf_counter()
    while child.poll() is None:
        st = _stat(cg)
        trace.append((round(time.perf_counter() - t0, 2),
                      _mb(cg, "memory.current"),
                      round(st.get("anon", 0) / 2**20, 1),
                      round(st.get("file_mapped", 0) / 2**20, 1),
                      round(st.get("file", 0) / 2**20, 1),
                      # cgroup v2 memory.stat reports bytes, not pages; a 4096
                      # factor here would overstate every refault 4096-fold.
                      round(st.get("workingset_refault_file", 0) / 2**20, 1)))
        time.sleep(POLL_S)

    out, err = child.communicate()
    peak_mb = _mb(cg, "memory.peak")          # bytes, and survives the exit
    events = _events(cg)
    swap_used = _read(os.path.join(cg, "memory.swap.current"), "0")
    host = host_state()
    _rmdir(cg)

    def top(i):
        return round(max((t[i] for t in trace), default=0.0), 1)

    row = dict(
        config=config, budget_x=budget_x,
        budget_mb=None if budget_bytes is None else round(budget_bytes / 2**20, 1),
        cache=cache, rep=rep, exit_code=child.returncode,
        cgroup_peak_mb=peak_mb,                       # kernel high-water mark
        cgroup_peak_x=None if peak_mb is None else round(peak_mb * 2**20 / CUBE_BYTES, 2),
        trace_peak_mb=top(1),                         # cross-check for the above
        anon_max_mb=top(2),                          # what the stage must keep
        file_mapped_max_mb=top(3),                   # the mapped input, while resident
        file_max_mb=top(4),                          # all page cache charged to the cell
        refault_mb=top(5),                           # pages dropped and read again
        capped_events=events.get("max", 0), oom=events.get("oom", 0),
        oom_kill=events.get("oom_kill", 0), swap_used_kb=int(swap_used or 0),
        host=host, load_cores=load_cores,
        trace=trace[:200],
    )
    if child.returncode == 0 and out.strip():
        worker = json.loads(out.strip().splitlines()[-1])
        for key in ("load_s", "compute_s", "save_s", "sync_s", "total_s",
                    "peak_stage_mb", "peak_array_mb", "rss_anon_mb", "write_mb"):
            row[key] = worker.get(key)
        row["stage_s"] = round(sum(worker.get(k) or 0 for k in
                                   ("load_s", "compute_s", "save_s", "sync_s")), 3)
    else:
        row["stderr"] = (err or "").strip()[-400:]
    return row


def _mkcell(cg, tag):
    """Create the cell cgroup as this user.

    Ownership is the whole trick: kernfs gives the control files the euid that
    created the directory, so a directory made by this user yields user-writable
    memory.max. Made with sudo, the same files come out root-owned and the cap
    cannot be set -- which is why delegation happens once in setup() and every cell
    then costs no privilege escalation at all.
    """
    os.makedirs(cg)


def _write(path, value):
    with open(path, "w") as f:
        f.write(value)


def _mb(cg, name):
    """A cgroup file holding bytes, reported in MB."""
    v = _read(os.path.join(cg, name))
    return None if v in (None, "") else round(int(v) / 2**20, 1)


def _rmdir(cg):
    for f in ("memory.max",):
        try:
            _write(os.path.join(cg, f), "max")
        except OSError:
            pass
    try:
        shutil.rmtree(cg, ignore_errors=True)
    except OSError:
        pass
    if os.path.isdir(cg):
        os.rmdir(cg)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run(reps, load_cores, configs, budgets, cache):
    cells = [(c, b) for c in configs for b in budgets]
    print(f"{len(cells) * reps} cells: {len(cells)} combinations x "
          f"{reps} reps, order rotated per rep")
    with open(OUT, "a") as f:
        for rep in range(reps):
            order = cells[rep % len(cells):] + cells[:rep % len(cells)]
            for i, (config, budget) in enumerate(order):
                procs = _start_load(load_cores) if load_cores else None
                budget = budget if budget == "max" else float(budget)
                row = cell(config, budget, cache, rep, load_cores=load_cores)
                _stop_load(procs)
                row["order"] = i
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(f"  rep {rep} order {i}  {config:14s} budget {str(budget):>4s}  "
                      f"peak {row['cgroup_peak_mb']} MB ({row['cgroup_peak_x']}x)  "
                      f"anon {row['anon_max_mb']}  file {row['file_max_mb']}  "
                      f"refault {row['refault_mb']} MB  stage {row.get('stage_s')} s  "
                      f"oom {row['oom_kill']}", flush=True)
    print(f"\nrows appended to {OUT}")


def _start_load(n):
    """n busy loops. Deliberately unpinned: contention is the cell *sharing* the
    cores, so H4 asks whether a starved cell peaks higher (it should not) or only
    takes longer (it should)."""
    return [subprocess.Popen(["sh", "-c", "while :; do :; done"]) for _ in range(n)]


def _stop_load(procs):
    for p in procs or ():
        p.terminate()
    for p in procs or ():
        p.wait()


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    mode = argv[1]
    if mode == "setup":
        setup()
    elif mode == "cell":
        config, budget, cache, rep = argv[2], argv[3], argv[4], int(argv[5])
        budget = budget if budget == "max" else float(budget)
        print(json.dumps(cell(config, budget, cache, rep)))
    elif mode == "work":
        work(argv[2], argv[3], int(argv[4]), argv[5] if len(argv) > 5 else None)
    elif mode == "run":
        reps = int(argv[2]) if len(argv) > 2 else 3
        load = 0
        if "--load" in argv:
            load = int(argv[argv.index("--load") + 1])
        run(reps, load, CONFIGS, BUDGETS, os.environ.get("CACHE", "hot"))
    else:
        raise SystemExit(f"unknown mode: {mode}")


if __name__ == "__main__":
    main(sys.argv)
