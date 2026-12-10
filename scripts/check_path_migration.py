"""Verify every moved/edited file against migration provenance, without writing evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.paths import migration


def digests(path):
    size = path.stat().st_size
    blob = hashlib.sha1(b'blob ' + str(size).encode('ascii') + b'\0')
    sha256 = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            blob.update(block)
            sha256.update(block)
    return blob.hexdigest(), sha256.hexdigest()


def verify(root=ROOT, allow_missing=False):
    root = Path(root).resolve()
    entries = migration()['entries']
    paths = [entry['new_path'] for entry in entries]
    if len(paths) != len(set(paths)):
        raise ValueError('Duplicate migration destination')
    checked, missing = [], []
    for entry in entries:
        path = (root / entry['new_path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Migration path escapes repository')
        if not path.is_file():
            missing.append(entry['new_path'])
            continue
        blob, sha256 = digests(path)
        if blob != entry['git_blob_sha1_after']:
            raise ValueError('Migrated blob mismatch: ' + entry['new_path'])
        if entry['sha256_after'] and sha256 != entry['sha256_after']:
            raise ValueError('Migrated SHA256 mismatch: ' + entry['new_path'])
        if entry['historical_frozen'] and (entry['content_changed'] or blob != entry['git_blob_sha1_before']):
            raise ValueError('Frozen evidence changed: ' + entry['old_path'])
        before = sha256
        if entry.get('original_copy'):
            original_blob, before = digests(root / entry['original_copy'])
            if original_blob != entry['git_blob_sha1_before'] or before != entry['sha256_before']:
                raise ValueError('Archived original mismatch: ' + entry['old_path'])
        checked.append(dict(old_path=entry['old_path'], new_path=entry['new_path'],
                            sha256_before=before, sha256_after=sha256, historical_frozen=entry['historical_frozen']))
    if missing and not allow_missing:
        raise ValueError(f'Missing {len(missing)} migrated files; use a full checkout. First: {missing[0]}')
    return dict(status='partial_checkout_verified' if missing else 'passed', source_commit=migration()['source_commit'],
                verified_files=len(checked), missing_files=len(missing), entries=checked, missing=missing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-missing', action='store_true', help='Partial-checkout audit only; CI must not use this')
    parser.add_argument('--output', type=Path, help='New JSON report path outside frozen evidence')
    args = parser.parse_args()
    result = verify(allow_missing=args.allow_missing)
    if args.output:
        output = args.output.resolve()
        if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / '.local'):
            raise ValueError('Output inside repository must be under .local/')
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('x', encoding='utf-8') as stream:
            json.dump(result, stream, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k not in ('entries', 'missing')}, indent=2))


if __name__ == '__main__':
    main()
