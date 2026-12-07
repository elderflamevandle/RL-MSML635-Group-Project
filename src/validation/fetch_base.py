"""Restore the pinned base inside this folder after a Git-only checkout."""
from validation_support.runner import ensure_base
if __name__ == '__main__':
    print(ensure_base(download=True))
