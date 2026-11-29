"""Package source for Colab upload, excluding environments, data and results."""
import zipfile
from pathlib import Path


def package(destination: Path) -> Path:
    root = Path(__file__).resolve().parent.parent
    destination = destination.resolve()
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ["src", "scripts", "tests", "configs", "notebooks",
                     "pyproject.toml", "requirements-colab.txt", "README.md"]:
            source = root / name
            for path in sorted(source.rglob("*") if source.is_dir() else [source]):
                if (path.is_file() and not path.is_symlink() and path != destination
                        and "__pycache__" not in path.parts and path.suffix != ".pyc"):
                    archive.write(path, path.relative_to(root))
    return destination


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("rl-rag-colab.zip"))
    print(package(ap.parse_args().out))
