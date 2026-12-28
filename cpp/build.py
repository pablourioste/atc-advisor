"""Compile flight.cpp and routes.cpp into build/, one library for each. Needs Visual Studio with C++, or g++ or clang++ of 64 bits.

Run from the project folder:  python cpp/build.py
Without it everything works the same, only slower.
"""

import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "build"
SUFFIX = {"Windows": ".dll", "Darwin": ".dylib"}.get(platform.system(), ".so")


def visual_studio():
    """The file that prepares the compiler of Microsoft, or None."""
    finder = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if not finder.exists():
        return None
    ask = [str(finder), "-latest", "-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"]
    folder = subprocess.run(ask, capture_output=True, text=True).stdout.strip()
    return Path(folder) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if folder else None


def build(name, prepare):
    source, target = ROOT / "cpp" / f"{name}.cpp", OUT / f"atc_{name}{SUFFIX}"
    if prepare:
        script = OUT / "build.bat"
        script.write_text(f'@call "{prepare}" >nul\n@cl /nologo /std:c++17 /O2 /EHsc /W4 /LD "{source}" /Fo"{OUT}\\\\" /Fe"{target}"\n')
        done = subprocess.run(["cmd", "/c", str(script)])
    else:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            sys.exit("There is no C++ compiler. Everything works without it, only slower.")
        done = subprocess.run([compiler, "-std=c++17", "-O2", "-Wall", "-shared", "-fPIC", "-pthread", str(source), "-o", str(target)])
    return done.returncode


def main():
    OUT.mkdir(exist_ok=True)
    prepare = visual_studio()
    sys.exit(max(build(name, prepare) for name in sys.argv[1:] or ("flight", "routes")))


if __name__ == "__main__":
    main()
