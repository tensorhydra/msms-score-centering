"""Fetch study checkpoints from the public GitHub release. Requires Python 3.11+."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / 'models' / 'manifest.json'


def catalog(group='all'):
    items = json.loads(MANIFEST.read_bytes())['files']
    if group == 'all':
        return items
    if group == 'study':
        return [e for e in items if e['group'] in ('exposure', 'pairwise')]
    return [e for e in items if e['group'] == group]


def verify(path, entry):
    if path.stat().st_size != entry['size']:
        raise ValueError(f'Unexpected size for {path}')
    with path.open('rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != entry['sha256']:
            raise ValueError(f'Unexpected SHA-256 for {path}')


def obtain(entry, verify_only=False):
    info = json.loads(MANIFEST.read_bytes())
    path = ROOT / entry['path']
    if not path.resolve().is_relative_to(ROOT / 'cache') or path.name != entry['asset']:
        raise ValueError('Invalid checkpoint destination')
    if path.exists() or verify_only:
        verify(path, entry)
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{info['repository']}/releases/download/{info['tag']}/{entry['asset']}"
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / 'download'
        with urlopen(url, timeout=120) as source, temp.open('xb') as output:
            while block := source.read(1024 * 256):
                output.write(block)
                if output.tell() > entry['size']:
                    raise ValueError(f'Oversized response for {path.name}')
        verify(temp, entry)
        if path.exists():
            verify(path, entry)
        else:
            temp.replace(path)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('group', nargs='?', default='study',
                   choices=['study', 'exposure', 'pairwise', 'controls', 'all'])
    p.add_argument('--verify-only', action='store_true')
    p.add_argument('--asset', help='Fetch just one filename within the selected group')
    args = p.parse_args()
    items = [e for e in catalog(args.group) if args.asset is None or e['asset'] == args.asset]
    if not items:
        p.error('No matching asset in the selected group')
    for i, entry in enumerate(items, 1):
        path = obtain(entry, args.verify_only)
        print(f"{i}/{len(items)} verified {path.relative_to(ROOT)}", flush=True)


if __name__ == '__main__':
    main()
