"""Resolve and verify assets inside this demo directory only."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_catalog():
    return json.loads((ROOT / 'catalog.json').read_text())


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_assets(include_base=True):
    manifest = json.loads((ROOT / 'asset_manifest.json').read_text())
    checked = 0
    for relative, expected in manifest.items():
        if not include_base and relative.startswith('assets/base_model/'):
            continue
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f'Missing asset: {relative}. Run python fetch_base.py for base weights.')
        if path.is_symlink() or file_hash(path) != expected['sha256']:
            raise ValueError(f'Asset hash mismatch or symlink: {relative}')
        checked += 1
    return checked


def ensure_base(download=False):
    base = load_catalog()['base_model']
    manifest = json.loads((ROOT / 'asset_manifest.json').read_text())
    required = {k: v for k, v in manifest.items() if k.startswith(base['path'] + '/')}
    missing = [k for k in required if not (ROOT / k).is_file()]
    if missing and not download:
        raise FileNotFoundError('Base weights are missing. Run python fetch_base.py once before launching the demo.')
    if missing:
        from huggingface_hub import snapshot_download
        snapshot_download(base['model_id'], revision=base['revision'],
                          local_dir=ROOT / base['path'], cache_dir=ROOT / 'assets/hf_cache',
                          allow_patterns=[Path(k).name for k in required])
    for relative, expected in required.items():
        path = ROOT / relative
        if path.is_symlink() or file_hash(path) != expected['sha256']:
            raise ValueError(f'Base hash mismatch or symlink: {relative}')
    return ROOT / base['path']
