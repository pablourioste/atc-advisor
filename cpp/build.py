"""Compile flight.cpp into build/. Needs Visual Studio with C++, or g++ or clang++ of 64 bits.

Run from the project folder:  python cpp/build.py
Without it everything works the same, only slower.
"""

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
SOURCE, OUT = ROOT / "cpp" / "flight.cpp", ROOT / "build"
SUFFIX = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")


def visual_studio():
    """The file that prepares the compiler of Microsoft, or None."""
    finder = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if not finder.exists():
        return None
    ask = [str(finder), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"]
    folder = subprocess.run(ask, capture_output=True, text=True).stdout.strip()
    return Path(folder) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if folder else None


def main():
    OUT.mkdir(exist_ok=True)
    target, prepare = OUT / f"atc_flight{SUFFIX}", visual_studio()
    if prepare:
        script = OUT / "build.bat"
        script.write_text(f'@call "{prepare}" >nul\n@cl /nologo /std:c++17 /O2 /EHsc /W4 /LD "{SOURCE}" /Fo"{OUT}\\\\" /Fe"{target}"\n')
        done = subprocess.run(["cmd", "/c", str(script)])
    else:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            sys.exit("There is no C++ compiler. Everything works without it, only slower.")
        done = subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-shared", "-fPIC", str(SOURCE), "-o", str(target)])
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
