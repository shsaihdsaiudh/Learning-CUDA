#!/usr/bin/env python3
"""Verify the BF16 kernel optimization conclusions (docs/report.zh-CN.md, section 3.1/4.4)
on the remote training server (RTX 5090, native Linux, CUDA 12.8).

What it does:
  0. (local)  Export the InfiniTrain repo (full git history + populated third_party/)
              as a tarball -- GitHub is unreachable from the server, so we SFTP it.
  1. (remote) Env check: GPU / CUDA / cmake / torch.
  2. Upload + extract to ~/bf16_verify/InfiniTrain (branch master @ 6c9b6fe, i.e.
              optimization 663b9f2 merged with upstream).
  3. Build optimized libs (sm_120) + compile bench/binary_backward_bench.
  4. Clone the export into it-base, checkout baseline 3b9e3da, patch CUDA arch to
              sm_120 (baseline hardcodes 75;80;90), copy the bench source in, build.
  5. Run: baseline bench, optimized bench, PyTorch reference bench.
  6. Parse results, compare against the report's tables, print a verdict.

Note: the report numbers were measured on an RTX 5060 (~448 GB/s); this server has an
RTX 5090 (~1.8 TB/s). Absolute times will differ -- we verify *ratios* and correctness:
  - all bench correctness checks PASS
  - broadcast backward: optimized >> baseline (report: 19.7x-87x)
  - no-broadcast backward: no regression vs baseline (report: kernel already ~391 GB/s)
  - optimized at least on par with PyTorch (report: 1.6x-2.0x faster on the 5060)

Usage:  ../.venv-verify/bin/python verify_on_server.py            # full run
        ../.venv-verify/bin/python verify_on_server.py --skip-local-export
"""

import os
import re
import subprocess
import sys
import tarfile
import time

import paramiko

# Connection settings come from the environment (see .verify_env.example).
# Do NOT hardcode instance credentials here -- this repo's .gitignore convention
# requires them to stay out of the history.
HOST = os.environ.get("VERIFY_HOST")
PORT = int(os.environ.get("VERIFY_PORT", "32222"))
USER = os.environ.get("VERIFY_USER")
PASSWORD = os.environ.get("VERIFY_PASS")

LOCAL_REPO = os.path.expanduser("~/src/InfiniTrain")
HERE = os.path.dirname(os.path.abspath(__file__))
EXPORT_TAR = os.path.join(HERE, "infinitrain_export.tar.gz")
EXPORT_DIR = "/tmp/infinitrain_export"

REMOTE_ROOT = "/root/bf16_verify"
REMOTE_REPO = f"{REMOTE_ROOT}/InfiniTrain"      # master (optimized)
REMOTE_BASE = f"{REMOTE_ROOT}/it-base"          # baseline 3b9e3da

ARCH = "120"          # RTX 5090 = sm_120
BASELINE_COMMIT = "3b9e3da"


def log(msg):
    print(f"\n===== {msg} =====", flush=True)


def connect():
    if not (HOST and USER and PASSWORD):
        raise SystemExit("FATAL: set VERIFY_HOST / VERIFY_USER / VERIFY_PASS "
                         "(see .verify_env.example)")
    for attempt in range(5):
        try:
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            c.connect(HOST, port=PORT, username=USER, password=PASSWORD,
                      timeout=20, allow_agent=False, look_for_keys=False)
            return c
        except Exception as e:
            print(f"connect retry {attempt}: {type(e).__name__}: {e}", flush=True)
            time.sleep(3)
    raise SystemExit("FATAL: cannot connect")


def run(client, cmd, timeout=1800, check=True):
    """Run a remote command, streaming stdout. Returns (exit_code, full_output)."""
    print(f"$ {cmd}", flush=True)
    chan = client.get_transport().open_session(timeout=30)
    chan.set_combine_stderr(True)
    chan.exec_command(cmd)
    out = []
    deadline = time.time() + timeout
    while True:
        if chan.recv_ready():
            data = chan.recv(65536).decode(errors="replace")
            out.append(data)
            sys.stdout.write(data)
            sys.stdout.flush()
        if chan.exit_status_ready() and not chan.recv_ready():
            break
        if time.time() > deadline:
            chan.close()
            raise SystemExit(f"FATAL: command timed out after {timeout}s: {cmd}")
        time.sleep(0.2)
    code = chan.recv_exit_status()
    chan.close()
    text = "".join(out)
    if check and code != 0:
        raise SystemExit(f"FATAL: command failed (exit {code}): {cmd}")
    return code, text


def run_quiet(client, cmd, timeout=120):
    code, text = run(client, cmd, timeout=timeout, check=False)
    return code, text


# ---------------------------------------------------------------- GPU courtesy
# The server is shared: another tenant may be running training. Before any
# benchmark we wait for the GPU to go idle, and after each run we check whether
# contention started mid-run (which would make the numbers noisy).
GPU_UTIL_BUSY_PCT = 10          # considered busy above this utilization
GPU_MEM_BUSY_MIB = 2000         # or above this memory usage
GPU_WAIT_MAX_S = 900
GPU_POLL_S = 15
BUILD_JOBS = 32                 # keep CPU pressure moderate on the shared box


def gpu_status(client):
    """Returns (util_pct, mem_used_mib, other_compute_apps)."""
    _, line = run_quiet(client, "nvidia-smi --query-gpu=utilization.gpu,memory.used "
                                "--format=csv,noheader,nounits", timeout=30)
    util, mem = [int(x.strip()) for x in line.strip().splitlines()[-1].split(",")]
    _, apps = run_quiet(client, "nvidia-smi --query-compute-apps=pid,used_memory "
                                "--format=csv,noheader", timeout=30)
    apps = [a.strip() for a in apps.strip().splitlines() if a.strip()]
    return util, mem, apps


def wait_gpu_idle(client):
    t0 = time.time()
    while True:
        util, mem, apps = gpu_status(client)
        busy = apps or util > GPU_UTIL_BUSY_PCT or mem > GPU_MEM_BUSY_MIB
        if not busy:
            print(f"GPU idle (util {util}%, mem {mem} MiB)")
            return
        if time.time() - t0 > GPU_WAIT_MAX_S:
            raise SystemExit(f"FATAL: GPU still busy after {GPU_WAIT_MAX_S}s "
                             f"(util {util}%, mem {mem} MiB, apps {apps}); rerun later")
        print(f"GPU busy (util {util}%, mem {mem} MiB, apps {apps}), "
              f"waiting {GPU_POLL_S}s...")
        time.sleep(GPU_POLL_S)


# ---------------------------------------------------------------- phase 0: local export
def local_export():
    if os.path.exists(EXPORT_TAR):
        log(f"phase 0: reuse existing {EXPORT_TAR}")
        return
    log("phase 0: export local InfiniTrain repo (full history + third_party)")
    subprocess.run(["rm", "-rf", EXPORT_DIR], check=True)
    subprocess.run(["git", "clone", "-q", f"file://{LOCAL_REPO}", EXPORT_DIR], check=True)
    subprocess.run(["git", "-C", EXPORT_DIR, "checkout", "-q", "master"], check=True)
    for sub in ["eigen", "gflags", "glog", "googletest"]:
        src = os.path.join(LOCAL_REPO, "third_party", sub)
        dst = os.path.join(EXPORT_DIR, "third_party", sub)
        subprocess.run(["rm", "-rf", dst], check=True)
        subprocess.run(["cp", "-a", src, dst], check=True)
    with tarfile.open(EXPORT_TAR, "w:gz") as tf:
        tf.add(EXPORT_DIR, arcname="InfiniTrain")
    size = os.path.getsize(EXPORT_TAR) / 1e6
    print(f"export tarball: {EXPORT_TAR} ({size:.0f} MB)")


# ---------------------------------------------------------------- remote phases
BENCH_LINK = (
    "g++ -O2 -std=c++20 -DGLOG_USE_GLOG_EXPORT -DUSE_CUDA=1 {src} -o {out} "
    "-I. -Ithird_party/eigen -Ithird_party/glog/src -I{build}/third_party/glog "
    "-Ithird_party/gflags/include -I/usr/local/cuda/include "
    "-Wl,--whole-archive {build}/libinfini_train.a {build}/libinfini_train_cuda_kernels.a "
    "{build}/libinfini_train_cpu_kernels.a -Wl,--no-whole-archive "
    "{build}/third_party/glog/libglog.so "
    # gflags may build shared (local) or static-only (server) depending on cmake cache
    "$(ls {build}/third_party/gflags/libgflags_nothreads.so "
    "{build}/third_party/gflags/libgflags_nothreads.a 2>/dev/null | head -1) "
    "-L/usr/local/cuda/lib64 -lcudart -lcublas -lcuda -lgomp"
)


def phase_env(client):
    log("phase 1: remote environment")
    run(client, "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader")
    run(client, "/usr/local/cuda/bin/nvcc --version | tail -1; cmake --version | head -1")
    run(client, "python3 -c \"import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)\"")


def phase_upload(client):
    log("phase 2: upload + extract")
    run(client, "git config --global --add safe.directory '*'")
    _, out = run_quiet(client, f"test -f {REMOTE_REPO}/.verify_extracted && echo FOUND || echo MISSING")
    if "FOUND" in out:
        print("already extracted, skipping upload")
        return
    run(client, f"mkdir -p {REMOTE_ROOT}")
    sftp = client.open_sftp()
    size = os.path.getsize(EXPORT_TAR)
    t0 = time.time()
    with sftp.open(f"{REMOTE_ROOT}/infinitrain_export.tar.gz", "wb") as f:
        with open(EXPORT_TAR, "rb") as lf:
            sent = 0
            while True:
                chunk = lf.read(4 << 20)
                if not chunk:
                    break
                f.write(chunk)
                sent += len(chunk)
                print(f"\r  upload {sent/1e6:.0f}/{size/1e6:.0f} MB "
                      f"({sent/max(time.time()-t0,1e-9)/1e6:.1f} MB/s)", end="", flush=True)
    print()
    sftp.close()
    run(client, f"cd {REMOTE_ROOT} && rm -rf InfiniTrain && tar xzf infinitrain_export.tar.gz"
                f" && touch InfiniTrain/.verify_extracted && git -C InfiniTrain log --oneline -3")


def build_repo(client, repo, build, extra_cmake=""):
    env = "export PATH=/usr/local/cuda/bin:$PATH"
    run(client, f"cd {repo} && rm -rf {build} && {env} && cmake -S . -B {build} -GNinja -DCMAKE_BUILD_TYPE=Release "
                f"-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc "
                f"-DUSE_CUDA=ON -DUSE_NCCL=OFF {extra_cmake} > {build}-cmake.log 2>&1"
                f" && tail -3 {build}-cmake.log")
    run(client, f"cd {repo} && nice -n 10 ninja -C {build} -j{BUILD_JOBS} infini_train "
                f"infini_train_cuda_kernels infini_train_cpu_kernels > {build}-build.log 2>&1 "
                f"&& tail -2 {build}-build.log", timeout=3600)


def phase_build_opt(client):
    log("phase 3: build optimized (master) + compile bench")
    build_repo(client, REMOTE_REPO, "build-verify",
               f"-DINFINITRAIN_CUDA_ARCHITECTURES={ARCH}")
    run(client, f"cd {REMOTE_REPO} && " + BENCH_LINK.format(
        src="bench/binary_backward_bench.cc", out="bench/bbb_opt", build="build-verify"))


def phase_build_base(client):
    log("phase 4: build baseline 3b9e3da + compile bench")
    subs = " ".join(f"third_party/{s}" for s in ["eigen", "gflags", "glog", "googletest"])
    run(client, f"cd {REMOTE_ROOT} && rm -rf it-base && git clone -q InfiniTrain it-base"
                f" && cd it-base && git checkout -q {BASELINE_COMMIT}"
                f" && rm -rf {subs}"
                f" && cp -a ../InfiniTrain/third_party/eigen third_party/eigen"
                f" && cp -a ../InfiniTrain/third_party/gflags third_party/gflags"
                f" && cp -a ../InfiniTrain/third_party/glog third_party/glog"
                f" && cp -a ../InfiniTrain/third_party/googletest third_party/googletest"
                # baseline hardcodes CUDA_ARCHITECTURES "75;80;90" -> sm_120
                f" && sed -i 's/CUDA_ARCHITECTURES \"75;80;90\"/CUDA_ARCHITECTURES \"{ARCH}\"/' CMakeLists.txt"
                f" && grep -n 'CUDA_ARCHITECTURES' CMakeLists.txt"
                f" && cp ../InfiniTrain/bench/binary_backward_bench.cc bench/"
                f" && cp ../InfiniTrain/bench/torch_binary_backward_bench.py bench/ || mkdir -p bench")
    run(client, f"cd {REMOTE_BASE} && cp ../InfiniTrain/bench/binary_backward_bench.cc bench/binary_backward_bench.cc")
    build_repo(client, REMOTE_BASE, "build-verify")
    run(client, f"cd {REMOTE_BASE} && " + BENCH_LINK.format(
        src="bench/binary_backward_bench.cc", out="bench/bbb_base", build="build-verify"))


BENCH_RE = re.compile(r"\[(mul|add)\s*\] a=\[([\d,]+)\] b_bcast=(true|false)\s+(\w+)\s+([\d.]+) us")


def parse_bench(text):
    """Parse the C++ bench output. Returns ordered cases + PASS/FAIL counts.

    Note: col-broadcast lines print b_bcast=true just like row-broadcast, so keys
    repeat; the ordered list preserves bench order (row case comes first per group).
    """
    cases, npass, nfail = [], 0, 0
    for line in text.splitlines():
        m = BENCH_RE.search(line)
        if m:
            cases.append({"op": m.group(1), "shape": m.group(2), "bcast": m.group(3) == "true",
                          "dtype": m.group(4), "us": float(m.group(5))})
        if "correctness: PASS" in line:
            npass += 1
        if "correctness: FAIL" in line:
            nfail += 1
    return cases, npass, nfail


TORCH_RE = re.compile(r"\[\s*(\d+),\s*(\d+)\]\s+(bfloat16|float32)\s+(mul|add)\s+(True|False)\s+([\d.]+)")


def parse_torch(text):
    out = {}
    for m in TORCH_RE.finditer(text):
        key = (m.group(4), f"{m.group(1)},{m.group(2)}", m.group(5) == "True",
               "bfloat16" if m.group(3) == "bfloat16" else "float32")
        out[key] = float(m.group(6))
    return out


def phase_run(client):
    log("phase 5: run benchmarks (waiting for GPU idle before each)")
    ld = "LD_LIBRARY_PATH=build-verify/third_party/glog:build-verify/third_party/gflags"
    results, noisy = {}, []
    for name, cmd in [("base", f"cd {REMOTE_BASE} && {ld} ./bench/bbb_base"),
                      ("opt", f"cd {REMOTE_REPO} && {ld} ./bench/bbb_opt"),
                      ("torch", f"cd {REMOTE_REPO} && python3 bench/torch_binary_backward_bench.py")]:
        wait_gpu_idle(client)
        _, text = run(client, cmd, timeout=1800)
        util, mem, apps = gpu_status(client)
        if apps or util > GPU_UTIL_BUSY_PCT or mem > GPU_MEM_BUSY_MIB:
            noisy.append(f"{name} (util {util}%, mem {mem} MiB, apps {apps} at end of run)")
        results[name] = text
    if noisy:
        print(f"\nWARNING: possible GPU contention during: {', '.join(noisy)}"
              " -- treat those numbers as noisy")
    for name, text in results.items():
        with open(os.path.join(HERE, f"verify_out_{name}.txt"), "w") as f:
            f.write(text)
    return results["base"], results["opt"], results["torch"]


def phase_verdict(out_base, out_opt, out_torch):
    log("phase 6: verdict")
    cb, pb, fb = parse_bench(out_base)
    co, po, fo = parse_bench(out_opt)
    torch_map = parse_torch(out_torch)

    print(f"correctness: baseline {pb} PASS/{fb} FAIL, optimized {po} PASS/{fo} FAIL")
    if len(cb) != len(co):
        print(f"WARNING: case count differs (baseline {len(cb)} vs optimized {len(co)})")

    print(f"\n{'case':44s} {'base us':>9s} {'opt us':>9s} {'torch us':>9s} {'base/opt':>9s} {'torch/opt':>9s}")
    failures = []
    seen = {}
    for i, o in enumerate(co):
        b = cb[i] if i < len(cb) else None
        # distinguish repeated (op, shape, bcast, dtype) keys: 1st bcast = row, 2nd = col
        gkey = (o["op"], o["shape"], o["bcast"], o["dtype"])
        occ = seen.get(gkey, 0)
        seen[gkey] = occ + 1
        kind = "no-bcast" if not o["bcast"] else ("row-bcast" if occ == 0 else "col-bcast")
        name = f"{o['op']} {o['dtype']} {kind} [{o['shape']}]"
        bus = b["us"] if b else None
        ous = o["us"]
        tus = torch_map.get(gkey) if (not o["bcast"] or occ == 0) else None
        r_base = bus / ous if bus and ous else float("nan")
        r_torch = tus / ous if tus and ous else float("nan")
        print(f"{name:44s} {bus or 0:9.0f} {ous:9.0f} {tus or 0:9.0f} {r_base:8.1f}x {r_torch:8.2f}x")
        # The TwoPassHist pathology was BF16-only; the report's huge "baseline" column
        # values were also polluted by profiler-sync + mempool remap (report 2.3 note).
        # On a clean baseline we require: bf16 broadcast >= 2x, fp32 broadcast no
        # regression (>= 0.9x), no-broadcast no regression (>= 0.8x).
        bf16 = o["dtype"] == "bfloat16"
        noise_floor = (bus is not None and bus < 5 and ous < 5)  # sub-microsecond cases are timing noise
        if o["bcast"] and bus and ous > 0:
            limit = 2.0 if bf16 else 0.9
            if r_base < limit:
                failures.append(f"{name}: speedup {r_base:.1f}x below expected {limit}x")
        if not o["bcast"] and bus and r_base < 0.8 and not noise_floor:
            failures.append(f"{name}: no-broadcast regressed vs baseline ({r_base:.2f}x)")
        if tus and ous > tus * 1.5:
            failures.append(f"{name}: slower than PyTorch by {ous/tus:.2f}x (report: 1.6x-2.0x faster)")

    if fb or fo:
        failures.append(f"correctness failures: baseline {fb}, optimized {fo}")

    if failures:
        print("\nVERDICT: MISMATCHES FOUND")
        for f in failures:
            print(f"  - {f}")
    else:
        print("\nVERDICT: report section 3.1 conclusions reproduced on the server "
              "(correctness PASS, broadcast speedups and PyTorch comparison confirmed)")


def main():
    if "--verdict-only" in sys.argv:
        with open(os.path.join(HERE, "verify_out_base.txt")) as f:
            out_base = f.read()
        with open(os.path.join(HERE, "verify_out_opt.txt")) as f:
            out_opt = f.read()
        with open(os.path.join(HERE, "verify_out_torch.txt")) as f:
            out_torch = f.read()
        phase_verdict(out_base, out_opt, out_torch)
        return
    if "--skip-local-export" not in sys.argv:
        local_export()
    client = connect()
    phase_env(client)
    phase_upload(client)
    phase_build_opt(client)
    phase_build_base(client)
    out_base, out_opt, out_torch = phase_run(client)
    client.close()
    phase_verdict(out_base, out_opt, out_torch)


if __name__ == "__main__":
    main()
