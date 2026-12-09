"""Run an analysis folder's 01_SDM.py from the repository root.

Every analysis folder has exactly one main script, 01_SDM.py. This finds them and
runs the ones asked for, from the repository root, with the same Python.

    .venv/bin/python run.py --list
    .venv/bin/python run.py all --example          # dry run of the whole pipeline on made-up data
    .venv/bin/python run.py all                    # every in-scope analysis, in dependency order
    .venv/bin/python run.py Occurrence
    .venv/bin/python run.py Call_density BFI       # in that order; stops at the first failure
    .venv/bin/python run.py Joint                  # short name, if it is unique (= Integrated/Joint)
    .venv/bin/python run.py Integrated/Joint -- --species "Ortalis columbiana"

Arguments after -- are passed to the script (one folder only). Every analysis
reads its inputs from the shared Inputs/ folder and writes its results into its
own folder (see API.md). --inputs and --results change both; --example reads
Example_inputs/ and writes to Example_results/.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = "01_SDM.py"
SKIP = {".venv", ".git", "__pycache__", "Example_results"}
EXAMPLE_INPUTS = ROOT / "Example_inputs"
EXAMPLE_RESULTS = ROOT / "Example_results"

# In-scope analyses in dependency order, run by `run.py all`. Call_density comes
# first because BFI and both Integrated analyses read its output. EXAMPLE and
# Extras/ are not part of the pipeline. Keep this in step with the pipeline
# table in README.md.
PIPELINE = ["Call_density", "Occurrence", "BFI", "Integrated/Two_stage", "Integrated/Joint"]


def analyses() -> dict[str, Path]:
    """Folder (relative to the root, with /) -> its 01_SDM.py."""
    found = {}
    for script in sorted(ROOT.rglob(SCRIPT)):
        relative = script.parent.relative_to(ROOT)
        if not SKIP & set(relative.parts):
            found[relative.as_posix()] = script
    return found


def resolve(name: str, found: dict[str, Path]) -> str:
    name = name.strip("/").replace("\\", "/")
    if name in found:
        return name
    matches = [key for key in found
               if key.lower() == name.lower() or key.lower().rsplit("/", 1)[-1] == name.lower()]
    if len(matches) == 1:
        return matches[0]
    if matches:
        sys.exit(f"Error: {name!r} is ambiguous: {', '.join(matches)}")
    sys.exit(f"Error: no {SCRIPT} for {name!r}. Analyses: {', '.join(found)}")


def main() -> None:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        split = argv.index("--")
        argv, extra = argv[:split], argv[split + 1:]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], epilog="Arguments after -- go to the script.")
    parser.add_argument("folders", nargs="*",
                        help="analysis folders, e.g. Occurrence or Integrated/Joint, or 'all' for the pipeline")
    parser.add_argument("--list", action="store_true", help="list the analysis folders and exit")
    parser.add_argument("--keep-going", action="store_true",
                        help="carry on after a failure and list the failures at the end")
    parser.add_argument("--example", action="store_true",
                        help="use the made-up data in Example_inputs/ and write to Example_results/")
    parser.add_argument("--inputs", type=Path, help="inputs folder, laid out like Inputs/ (default: Inputs/)")
    parser.add_argument("--results", type=Path,
                        help="write results under this folder instead of into each analysis folder")
    args = parser.parse_args(argv)
    if args.example and (args.inputs or args.results):
        sys.exit("Error: --example cannot be combined with --inputs or --results.")
    if args.example:
        args.inputs, args.results = EXAMPLE_INPUTS, EXAMPLE_RESULTS
    environment = dict(os.environ)
    if args.inputs:
        if not args.inputs.is_dir():
            sys.exit(f"Error: inputs folder not found: {args.inputs}")
        environment["SDM_INPUTS_DIR"] = str(args.inputs.resolve())
    if args.results:
        environment["SDM_RESULTS_DIR"] = str(args.results.resolve())

    found = analyses()
    if args.list or not args.folders:
        print("Analyses (folders with a " + SCRIPT + "):")
        for name in found:
            print("  " + name)
        print("Pipeline order (run.py all): " + " -> ".join(PIPELINE))
        if not args.folders and not args.list:
            print(f"\nUsage: {Path(sys.executable).name} run.py <folder> [<folder> ...] [-- script arguments]")
        return

    folders = [name for folder in args.folders for name in (PIPELINE if folder.lower() == "all" else [folder])]
    if extra and len(folders) > 1:
        sys.exit("Error: arguments after -- can only be given with one folder.")
    failed = []
    for name in [resolve(folder, found) for folder in folders]:
        command = [sys.executable, str(found[name].relative_to(ROOT)), *extra]
        print(f"=== {name}: {' '.join(command[1:])}", flush=True)
        start = time.time()
        code = subprocess.call(command, cwd=ROOT, env=environment)
        if code != 0:
            print(f"=== {name} failed (exit code {code})", flush=True)
            failed.append(name)
            if not args.keep_going:
                sys.exit(1)
            continue
        print(f"=== {name} done in {time.time() - start:.0f} s", flush=True)
    if failed:
        sys.exit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
