"""Run each study point in its own process. Requires Python 3.10+."""

import argparse
import csv
import hashlib
import itertools
import json
import os
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRICS = (
    "iterations",
    "setup_s",
    "solve_s",
    "total_s",
    "peak_mib",
    "operator_complexity",
)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", nargs="+", metavar="[LABEL=]PATH")
    parser.add_argument(
        "--case", nargs="+", choices=("plate", "package"), default=["plate", "package"]
    )
    parser.add_argument("--order", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    parser.add_argument("--size", nargs="+", default=["1M", "2M", "4M"])
    for axis in "xyz":
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--" + axis, type=float)
        group.add_argument("--n" + axis, type=int)
    parser.add_argument("--refine", type=int, nargs="+", default=[1])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tol", type=float, default=1e-7)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "results")
    args = parser.parse_args()
    if min(args.repeat, args.threads, *args.refine) < 1 or not 0 < args.tol < 1:
        parser.error("Expected positive counts and 0 < tol < 1")
    if not args.exe:
        binary = "thermoelasticity.exe" if os.name == "nt" else "thermoelasticity"
        candidates = [ROOT / "build" / d / binary for d in ("Release", "")]
        args.exe = [str(next((p for p in candidates if p.is_file()), candidates[-1]))]
    variants = {}
    for item in args.exe:
        label, _, path = item.rpartition("=")
        exe = Path(path).resolve()
        label = label or exe.stem
        if not exe.is_file() or label in variants:
            parser.error(f"Missing executable or duplicate label: {item}")
        variants[label] = (exe, hashlib.sha256(exe.read_bytes()).hexdigest())
    return args, variants


def main():
    args, variants = arguments()
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads), OMP_DYNAMIC="FALSE")
    grid = []
    for key in ("x", "y", "z", "nx", "ny", "nz"):
        if (value := getattr(args, key)) is not None:
            grid.extend(["--" + key, str(value)])
    args.out.mkdir(parents=True, exist_ok=True)
    with (
        (args.out / "runs.jsonl").open("w", encoding="utf8") as raw,
        (args.out / "summary.csv").open("w", newline="", encoding="utf8") as summary,
    ):
        writer = None
        print(
            "case order size refine variant dofs iters "
            "setup(s) solve(s) total(s) MiB Cop total_change"
        )
        for case, order, size, refine in itertools.product(
            args.case, args.order, args.size, args.refine
        ):
            command = [
                case,
                "--order",
                str(order),
                "--size",
                size,
                "--refine",
                str(refine),
                "--tol",
                str(args.tol),
                "--json",
                *grid,
            ]
            groups = {label: [] for label in variants}
            identity = None
            for trial in range(1, args.repeat + 1):
                for label, (exe, digest) in variants.items():
                    output = subprocess.check_output(
                        [str(exe), *command], env=env, text=True
                    )
                    run = json.loads(output)
                    run.update(
                        size=size,
                        refine=refine,
                        variant=label,
                        trial=trial,
                        sha256=digest,
                        command=command,
                    )
                    print(json.dumps(run), file=raw, flush=True)
                    key = [
                        run[k]
                        for k in (
                            "case",
                            "order",
                            "nx",
                            "ny",
                            "nz",
                            "layers",
                            "elements",
                            "dofs",
                            "threads",
                            "tol",
                        )
                    ]
                    if identity is not None and key != identity:
                        raise ValueError(
                            "Inconsistent grid or solver settings across variants"
                        )
                    if not 0 <= run["residual"] <= args.tol:
                        raise ValueError("Residual exceeds tolerance")
                    identity = key
                    groups[label].append(run)
            for label, runs in groups.items():
                row = {
                    k: v
                    for k, v in runs[0].items()
                    if k not in ("levels", "command", "trial")
                }
                row["repeat"] = len(runs)
                for k in (
                    *METRICS,
                    "grid_complexity",
                    "ms_per_iter",
                    "residual",
                    "warpage_um",
                    "displacement_um",
                    "von_mises_mpa",
                ):
                    row[k] = statistics.median(r[k] for r in runs)
                if label == next(iter(variants)):
                    baseline = row.copy()
                for k in METRICS:
                    row[k + "_pct"] = (
                        100 * (row[k] / baseline[k] - 1) if baseline[k] else None
                    )
                if writer is None:
                    writer = csv.DictWriter(summary, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                summary.flush()
                print(
                    case,
                    order,
                    size,
                    refine,
                    label,
                    row["dofs"],
                    *(f"{row[k]:.5g}" for k in METRICS),
                    f"{row['total_s_pct']:+.1f}%",
                    flush=True,
                )


if __name__ == "__main__":
    main()
