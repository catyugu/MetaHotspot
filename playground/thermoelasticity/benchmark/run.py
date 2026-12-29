"""Run the thermoelastic scaling benchmarks and write CSV to stdout."""

import argparse
import os
import subprocess
from pathlib import Path


def main():
    build = Path(__file__).resolve().parents[1] / "build"
    default = build / "Release/scale.exe" if os.name == "nt" else build / "scale"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scale",
        nargs="?",
        type=Path,
        default=default,
        help="path to the scale executable (default: %(default)s)",
    )
    parser.add_argument("--tol", help="relative PCG tolerance (default 1e-3)")
    args = parser.parse_args()
    scale = args.scale.resolve()
    if not scale.is_file():
        parser.error(f"scale executable not found: {scale}")

    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "false"
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS") or "4"

    def run(case, level):
        command = [str(scale), case, level, "--csv"]
        if args.tol is not None:
            command.extend(["--tol", args.tol])
        subprocess.run(command, env=env, check=True)

    print(
        "case,level,thread_limit,cells,free_dofs,iterations,relative_residual,"
        "setup_s,solve_s,peak_MiB,warpage_um",
        flush=True,
    )
    for level in ("coarse", "mid", "fine", "finer"):
        for case in ("plate", "package"):
            run(case, level)


if __name__ == "__main__":
    main()
