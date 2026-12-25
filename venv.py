import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"


def main() -> None:
    if sys.platform == "win32":
        venv_python = VENV_DIR / "Scripts" / "python.exe"
    else:
        venv_python = VENV_DIR / "bin" / "python"

    if not VENV_DIR.exists():
        subprocess.run(
            [sys.executable, "-m", "venv", str(VENV_DIR)],
            cwd=ROOT,
            check=True,
        )

    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
        cwd=ROOT,
        check=True,
    )
    subprocess.run([str(venv_python), str(ROOT / "app.py")], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
