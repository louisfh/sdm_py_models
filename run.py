"""Run an analysis folder's 01_SDM.py from the repository root.

Every analysis folder has exactly one main script, 01_SDM.py. This finds them and
runs the ones asked for, from the repository root, with the same Python.

    .venv/bin/python run.py --list
    .venv/bin/python run.py Occurrence
    .venv/bin/python run.py Call_density BFI       # in that order; stops at the first failure
    .venv/bin/python run.py Joint                  # short name, if it is unique (= Integrated/Joint)
    .venv/bin/python run.py Integrated/Joint -- --species "Ortalis columbiana"

Arguments after -- are passed to the script (one folder only).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPT = "01_SDM.py"
SKIP = {".venv", ".git", "__pycache__"}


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
    parser.add_argument("folders", nargs="*", help="analysis folders, e.g. Occurrence or Integrated/Joint")
    parser.add_argument("--list", action="store_true", help="list the analysis folders and exit")
    args = parser.parse_args(argv)

    found = analyses()
    if args.list or not args.folders:
        print("Analyses (folders with a " + SCRIPT + "):")
        for name in found:
            print("  " + name)
        if not args.folders and not args.list:
            print(f"\nUsage: {Path(sys.executable).name} run.py <folder> [<folder> ...] [-- script arguments]")
        return
    if extra and len(args.folders) > 1:
        sys.exit("Error: arguments after -- can only be given with one folder.")

    for name in [resolve(folder, found) for folder in args.folders]:
        command = [sys.executable, str(found[name].relative_to(ROOT)), *extra]
        print(f"=== {name}: {' '.join(command[1:])}", flush=True)
        start = time.time()
        code = subprocess.call(command, cwd=ROOT)
        if code != 0:
            sys.exit(f"=== {name} failed (exit code {code})")
        print(f"=== {name} done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
