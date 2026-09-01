#!/usr/bin/env python3
"""Per-commit verification of my CUDA-section commits on the shared server.

Builds and benches each commit in the BF16 optimization series and prints a
per-commit trajectory table:

  3b9e3da  (baseline, upstream)          -- from verify_out_base.txt if present
  a3a44b8  build: make CUDA setup configurable   (expect: perf identical to baseline)
  663b9f2  perf(cuda): optimize BF16 training kernels  (expect: the speedups)
  6c9b6fe  master (merge with upstream)  -- from verify_out_opt.txt if present

Expectation being checked: a3a44b8 must NOT change kernel performance vs 3b9e3da
(it is build-config only), and 663b9f2 delivers the improvements, unchanged by
the 6c9b6fe merge.

Usage: ../.venv-verify/bin/python verify_commits.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verify_on_server as v

COMMITS = ["a3a44b8", "663b9f2"]  # commits to build+run; baseline/master reused from saved files
HERE = os.path.dirname(os.path.abspath(__file__))


def build_and_run_commit(client, commit):
    repo = f"{v.REMOTE_ROOT}/it-{commit}"
    v.log(f"commit {commit}: checkout + build + bench")
    subs = " ".join(f"third_party/{s}" for s in ["eigen", "gflags", "glog", "googletest"])
    v.run(client, f"cd {v.REMOTE_ROOT} && rm -rf it-{commit} && git clone -q InfiniTrain it-{commit}"
                  f" && cd it-{commit} && git checkout -q {commit}"
                  f" && rm -rf {subs}"
                  f" && cp -a ../InfiniTrain/third_party/eigen third_party/eigen"
                  f" && cp -a ../InfiniTrain/third_party/gflags third_party/gflags"
                  f" && cp -a ../InfiniTrain/third_party/glog third_party/glog"
                  f" && cp -a ../InfiniTrain/third_party/googletest third_party/googletest"
                  # bench source only exists from 663b9f2 on; copy it in for older commits
                  f" && mkdir -p bench"
                  f" && cp ../InfiniTrain/bench/binary_backward_bench.cc bench/binary_backward_bench.cc")
    # a3a44b8 introduced INFINITRAIN_CUDA_ARCHITECTURES; both commits here have it
    v.build_repo(client, repo, "build-verify", f"-DINFINITRAIN_CUDA_ARCHITECTURES={v.ARCH}")
    v.run(client, f"cd {repo} && " + v.BENCH_LINK.format(
        src="bench/binary_backward_bench.cc", out="bench/bbb", build="build-verify"))
    v.wait_gpu_idle(client)
    _, text = v.run(client, f"cd {repo} && "
                            f"LD_LIBRARY_PATH=build-verify/third_party/glog:build-verify/third_party/gflags"
                            f" ./bench/bbb", timeout=1800)
    util, mem, apps = v.gpu_status(client)
    if apps or util > v.GPU_UTIL_BUSY_PCT or mem > v.GPU_MEM_BUSY_MIB:
        print(f"WARNING: possible GPU contention during {commit} bench -- numbers may be noisy")
    with open(os.path.join(HERE, f"verify_out_{commit}.txt"), "w") as f:
        f.write(text)
    return text


def load_saved(name):
    path = os.path.join(HERE, f"verify_out_{name}.txt")
    return open(path).read() if os.path.exists(path) else None


def main():
    client = v.connect()
    outputs = {}
    for commit in COMMITS:
        outputs[commit] = build_and_run_commit(client, commit)
    client.close()

    base_txt = load_saved("base")      # 3b9e3da
    opt_txt = load_saved("opt")        # 6c9b6fe (master)
    cb, pb, fb = v.parse_bench(base_txt) if base_txt else ([], 0, 0)
    co, po, fo = v.parse_bench(opt_txt) if opt_txt else ([], 0, 0)

    v.log("per-commit trajectory")
    series = [("3b9e3da baseline", cb)]
    for commit in COMMITS:
        cases, p, f_ = v.parse_bench(outputs[commit])
        print(f"{commit}: correctness {p} PASS/{f_} FAIL")
        if f_:
            print(f"FATAL: correctness failures at {commit}")
            return
        series.append((commit, cases))
    if co:
        series.append(("6c9b6fe master", co))

    print(f"\n{'case':44s}" + "".join(f"{label[:12]:>14s}" for label, _ in series))
    n = max(len(c) for _, c in series)
    for i in range(n):
        ref = series[0][1][i]
        name = f"{ref['op']} {ref['dtype']} {'bcast' if ref['bcast'] else 'no-bcast'} [{ref['shape']}]"
        row = f"{name:44s}"
        for _, cases in series:
            row += f"{cases[i]['us']:13.0f} " if i < len(cases) else " " * 14
        print(row)

    # checks: a3a44b8 ~= baseline; 663b9f2 == speedups; master ~= 663b9f2
    failures = []
    a3 = series[1][1]
    c6 = series[2][1]
    for i in range(len(cb)):
        if cb[i]["us"] > 5 and a3[i]["us"] / cb[i]["us"] > 1.2:
            failures.append(f"a3a44b8 slower than baseline on case {i} ({a3[i]['us']/cb[i]['us']:.2f}x)")
        if cb[i]["us"] > 5 and a3[i]["us"] / cb[i]["us"] < 0.8:
            failures.append(f"a3a44b8 faster than baseline on case {i}?? ({a3[i]['us']/cb[i]['us']:.2f}x) -- unexpected for a build-only commit")
    for i, c in enumerate(c6):
        if c["bcast"] and c["dtype"] == "bfloat16" and cb[i]["us"] > 5 and cb[i]["us"] / c["us"] < 2.0:
            failures.append(f"663b9f2 bf16 broadcast case {i} speedup only {cb[i]['us']/c['us']:.1f}x")
        if not c["bcast"] and cb[i]["us"] > 5 and cb[i]["us"] / c["us"] < 0.8:
            failures.append(f"663b9f2 no-broadcast case {i} regressed ({cb[i]['us']/c['us']:.2f}x)")
    if co:
        for i in range(len(c6)):
            if c6[i]["us"] > 5 and abs(co[i]["us"] / c6[i]["us"] - 1) > 0.15:
                failures.append(f"master differs from 663b9f2 on case {i} ({co[i]['us']/c6[i]['us']:.2f}x) -- merge changed kernel perf?")

    if failures:
        print("\nVERDICT: MISMATCHES FOUND")
        for f_ in failures:
            print(f"  - {f_}")
    else:
        print("\nVERDICT: per-commit trajectory as expected -- a3a44b8 perf-neutral, "
              "663b9f2 delivers the speedups, 6c9b6fe merge does not change kernel perf")


if __name__ == "__main__":
    main()
