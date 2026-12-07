"""Check the machine before anything else: Python, packages, memory, disk, GPU. Never prints key values.

Run: python 04_src/00_check_env.py
Next: bash run_demo.sh   (or the Colab notebook, Part A)
"""
import importlib
import os
import platform
import shutil
import sys

NEED = ["numpy", "pandas", "scipy", "sklearn", "yaml", "matplotlib", "torch"]


def main():
    ok = True
    print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
    if sys.version_info < (3, 10):
        print("  FIX: install Python 3.10 or newer.")
        ok = False
    for name in NEED:
        try:
            m = importlib.import_module(name)
            print(f"  {name:<11} {getattr(m, '__version__', 'ok')}")
        except ImportError:
            print(f"  {name:<11} MISSING. FIX: pip install -r requirements.txt")
            ok = False
    try:
        import torch
        print(f"  GPU available: {torch.cuda.is_available()} (the demo needs only the CPU)")
    except ImportError:
        pass
    free_gb = shutil.disk_usage(".").free / 1e9
    print(f"  Free disk: {free_gb:.1f} GB" + ("  FIX: free at least 2 GB" if free_gb < 2 else ""))
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
        print(f"  Memory: {ram:.1f} GB")
    except (ValueError, AttributeError, OSError):
        print("  Memory: not readable on this system")
    for key in ("GITHUB_TOKEN",):
        print(f"  {key}: {'set' if os.environ.get(key) else 'not set (not needed for the demo)'}")
    print("Environment OK. Next: bash run_demo.sh" if ok else "Fix the lines marked FIX, then run this again.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
