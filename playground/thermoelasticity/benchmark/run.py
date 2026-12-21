"""Run the thermoelastic scaling benchmarks and write CSV to stdout."""

import argparse
import os
from pathlib import Path
import subprocess


def main():
    build = Path(__file__).resolve().parents[1] / "build"
    default = build / "Release/scale.exe" if os.name == "nt" else build / "scale"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scale", nargs="?", type=Path, default=default,
                        help="path to the scale executable (default: %(default)s)")
    scale = parser.parse_args().scale.resolve()
    if not scale.is_file():
        parser.error(f"scale executable not found: {scale}")

    env = os.environ.copy()
    env["OMP_DYNAMIC"] = "false"
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS") or "4"

    def run(case, n):
        subprocess.run([str(scale), case, str(n)], env=env, check=True)

    print("case,n,thread_limit,cells,free_dofs,iterations,relative_residual,"
          "setup_s,solve_s,peak_MiB,warpage_um", flush=True)
    for case in ("plate", "package"):
        for n in (1, 2, 3):
            run(case, n)


if __name__ == "__main__":
    main()
