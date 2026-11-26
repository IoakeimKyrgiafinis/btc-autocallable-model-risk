"""Shared loader for the compiled _qlib module (used by the scripts in this folder)."""
import os
import pathlib
import sys


def import_qlib():
    """Import the compiled _qlib module from QLIB_BUILD_DIR or <repo>/build[/Release]."""
    root = pathlib.Path(__file__).resolve().parents[1]
    env = os.environ.get("QLIB_BUILD_DIR")
    candidates = [pathlib.Path(env)] if env else [root / "build", root / "build" / "Release"]
    for d in candidates:
        if d.is_dir():
            sys.path.insert(0, str(d))
    try:
        import _qlib
    except ImportError as exc:
        sys.exit("Cannot import the compiled module _qlib (%s).\n"
                 "Searched: %s\n"
                 "Build it first:  cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build\n"
                 "or point QLIB_BUILD_DIR at the directory holding _qlib*.so / _qlib*.pyd "
                 "(built for this same Python)."
                 % (exc, ", ".join(str(d) for d in candidates)))
    return _qlib
