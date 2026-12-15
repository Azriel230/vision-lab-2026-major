"""Create local .venv with the current Python 3.12. Never install system-wide."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv 

root = Path(__file__).resolve().parent
env = root/".venv"
python = env/("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install(*args):
    subprocess.run([str(python), "-m", "pip", "install", *args], cwd=root, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--torch", default="cpu", help="cpu, cuNNN or existing")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Run with Python 3.12 as described in START.md")
    if not python.exists():
        venv.create(env, with_pip=True)
    subprocess.run([str(python), "-c",
                    "import sys; assert sys.version_info[:2] == (3,12), sys.version"], check=True)
    install("--upgrade", "pip")
    if args.torch != "existing":
        if args.torch != "cpu" and not (args.torch.startswith("cu") and args.torch[2:].isdigit()):
            parser.error("Example: --torch cpu")
        install("torch", "torchvision", "--index-url",
                "https://download.pytorch.org/whl/" + args.torch)
    install("-r", "starter/requirements.txt", "ipykernel")
    subprocess.run([str(python), "-c",
                    "import torch,torchvision; print(torch.__version__,torchvision.__version__,"
                    "'CUDA available:', torch.cuda.is_available())"], check=True)
    subprocess.run([str(python), "-m", "work.scripts.m0", "check"], cwd=root, check=True)


if __name__ == "__main__":
    main()
