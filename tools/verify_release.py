"""Verify a BUILT distribution, in a throwaway environment, from outside the repository.

WHY THIS EXISTS. Verifying 0.10.2 by hand reported `AGREE: True` for a wheel that had not been
built. A shell `&&` chain broke on a glob that matched nothing, so the build never ran; the check
then imported `gradecore` from the current working directory (the repo) and read its version from
the source tree's egg-info. Both numbers agreed and both came from the working copy. Nothing in
the check could tell "verified the built distribution" from "verified the directory I was
standing in".

So this refuses, before reporting success, when:

  1. not exactly one gradecore wheel matches the expected version
  2. the wheel's package files differ from the source tree (a stale wheel built before an edit)
  3. the import resolves outside the temporary environment's site-packages
  4. the working directory is inside the repository
  5. the module version, the distribution version and the expected version disagree
  6. with --run-tests: the test suite, run against the INSTALLED wheel from a temporary
     directory, does not pass (or collects nothing)

A green version comparison is not evidence that a distribution was tested. Usage:

    python tools/verify_release.py 0.11.0 [--run-tests] [--pytest-path DIR] [--dist DIR]

--run-tests installs pytest into the throwaway environment (pinned, needs network) unless
--pytest-path names a directory that already holds pytest (for offline runs).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

PYTEST_PIN = "pytest==9.2.0"


def _fail(msg: str) -> None:
    raise SystemExit(f"release verification FAILED: {msg}")


def _clean_env(extra: dict | None = None) -> dict:
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": tempfile.gettempdir(),
           "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    env.update(extra or {})
    return env


def _check_wheel_matches_source(wheel: pathlib.Path, repo: pathlib.Path) -> None:
    src_dir = repo / "gradecore"
    src = {p.relative_to(repo).as_posix(): p.read_bytes()
           for p in src_dir.rglob("*") if p.is_file() and "__pycache__" not in p.parts
           and p.suffix in (".py", ".typed")}
    with zipfile.ZipFile(wheel) as z:
        built = {n: z.read(n) for n in z.namelist() if n.startswith("gradecore/")}
    if "gradecore/py.typed" not in built:
        _fail(f"{wheel.name} does not ship gradecore/py.typed")
    missing = sorted(set(src) - set(built))
    extra = sorted(set(built) - set(src))
    changed = sorted(n for n in set(src) & set(built) if src[n] != built[n])
    if missing or extra or changed:
        _fail(f"{wheel.name} does not match the source tree (stale or foreign wheel): "
              f"missing {missing}, extra {extra}, changed {changed}")


def verify(expected: str, repo: pathlib.Path | None = None, *, dist: pathlib.Path | None = None,
           run_tests: bool = False, pytest_path: str | None = None) -> None:
    repo = (repo or pathlib.Path(__file__).resolve().parent.parent).resolve()
    # Refuse a repo root we cannot identify. `__file__.parent.parent` is only the repository when
    # this script sits in its tools/ directory; a copy elsewhere resolves to something like "/",
    # which is a parent of every path and makes the cwd check below refuse for a false reason.
    if not (repo / "pyproject.toml").is_file():
        _fail(f"{repo} has no pyproject.toml, so it is not the repository root. This script must "
              f"run from the repo's tools/ directory, or be given an explicit repo path.")

    cwd = pathlib.Path.cwd().resolve()
    if cwd == repo or cwd.is_relative_to(repo):
        _fail(f"cwd {cwd} is inside the repository. Run this from elsewhere, or an import can "
              f"resolve to the working copy and the check proves nothing about the distribution.")

    dist = (dist or repo / "dist").resolve()
    wheels = sorted(dist.glob(f"gradecore-{expected}-*.whl"))
    if len(wheels) != 1:
        _fail(f"expected exactly one gradecore {expected} wheel in {dist}, found "
              f"{[w.name for w in wheels]}. Build first. An absent artifact must never read as "
              f"a pass, and two leave it ambiguous which was tested.")
    wheel = wheels[0]
    _check_wheel_matches_source(wheel, repo)

    if pytest_path:
        pp = pathlib.Path(pytest_path).resolve()
        if (pp / "gradecore").exists():
            _fail(f"--pytest-path {pp} contains a gradecore package, which could shadow the wheel")

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td).resolve()
        env = tdp / "venv"
        subprocess.run([sys.executable, "-m", "venv", str(env)], check=True, capture_output=True)
        py = env / "bin" / "python"
        r = subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps",
                            "--no-index", str(wheel)], capture_output=True, text=True,
                           env=_clean_env())
        if r.returncode:
            _fail(f"pip could not install {wheel.name}: {r.stderr.strip()[-400:]}")
        probe = (
            "import gradecore, json\n"
            "from importlib.metadata import version\n"
            "print(json.dumps({'file': gradecore.__file__,\n"
            "                  'module': gradecore.__version__,\n"
            "                  'dist': version('gradecore')}))\n"
        )
        r = subprocess.run([str(py), "-c", probe], cwd=td, capture_output=True, text=True,
                           env=_clean_env())
        if r.returncode:
            _fail(f"the installed wheel does not import: {r.stderr.strip()[-400:]}")
        got = json.loads(r.stdout)
        resolved = pathlib.Path(got["file"]).resolve()
        if not resolved.is_relative_to(env.resolve()):
            _fail(f"import resolved to {resolved}, outside the temporary environment. The source "
                  f"tree answered, not the installed distribution.")

        if got["module"] != expected or got["dist"] != expected:
            _fail(f"version mismatch: module {got['module']!r}, distribution {got['dist']!r}, "
                  f"expected {expected!r}")

        tests_summary = "not run"
        if run_tests:
            work = tdp / "t"
            shutil.copytree(repo / "tests", work / "tests",
                            ignore=shutil.ignore_patterns("__pycache__"))
            if (repo / "README.md").is_file():
                shutil.copy2(repo / "README.md", work / "README.md")
            extra = {}
            if pytest_path:
                extra["PYTHONPATH"] = str(pathlib.Path(pytest_path).resolve())
            else:
                r = subprocess.run([str(py), "-m", "pip", "install", "-q", "--no-cache-dir",
                                    PYTEST_PIN], capture_output=True, text=True, env=_clean_env())
                if r.returncode:
                    _fail(f"could not install {PYTEST_PIN}: {r.stderr.strip()[-400:]}")
            # Prove the tests will see the wheel, not a checkout, before trusting their result.
            r = subprocess.run([str(py), "-c", "import gradecore; print(gradecore.__file__)"],
                               cwd=work, capture_output=True, text=True, env=_clean_env(extra))
            if r.returncode or not pathlib.Path(r.stdout.strip()).resolve().is_relative_to(env):
                _fail(f"under the test environment gradecore resolves to {r.stdout.strip()!r}")
            r = subprocess.run([str(py), "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                               cwd=work, capture_output=True, text=True, env=_clean_env(extra))
            tail = r.stdout.strip().splitlines()[-1:] or [""]
            if r.returncode != 0 or " passed" not in tail[0]:
                _fail(f"the test suite failed against the installed wheel (rc {r.returncode}): "
                      + "\n".join(r.stdout.strip().splitlines()[-15:]))
            tests_summary = tail[0]

    print(f"release {expected} verified")
    print(f"  wheel     {wheel.name}")
    print(f"  imported  {resolved}")
    print(f"  module    {got['module']}   distribution {got['dist']}")
    print(f"  tests     {tests_summary}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="verify_release.py")
    ap.add_argument("version")
    ap.add_argument("--repo", help="repository root (default: this script's parent's parent)")
    ap.add_argument("--dist", help="directory holding the wheel (default: REPO/dist)")
    ap.add_argument("--run-tests", action="store_true",
                    help="run tests/ against the installed wheel")
    ap.add_argument("--pytest-path", help="directory with pytest for an offline --run-tests")
    a = ap.parse_args(argv)
    verify(a.version, pathlib.Path(a.repo) if a.repo else None,
           dist=pathlib.Path(a.dist) if a.dist else None,
           run_tests=a.run_tests, pytest_path=a.pytest_path)


if __name__ == "__main__":
    main()
