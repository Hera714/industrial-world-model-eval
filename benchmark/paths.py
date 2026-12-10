"""Resolve migrated paths without mutating historical manifests or process-wide APIs."""
from functools import lru_cache
import json
from pathlib import Path, PurePosixPath

_REPOSITORY = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def migration():
    """The checked-in ledger is path provenance, never a new experimental claim."""
    return json.loads((_REPOSITORY / 'reports/path_rename_manifest.json').read_text(encoding='utf-8'))


@lru_cache(maxsize=1)
def _lookup():
    return {entry['old_path']: entry for entry in migration()['entries']}


def current_relative(relative):
    """Translate exact files and known directory prefixes; unknown paths pass through."""
    value = str(relative).replace('\\', '/')
    entry = _lookup().get(value)
    if entry:
        return entry['new_path']
    prefixes = {
        'reports/week1/': 'reports/time_series_forecasting/',
        'reports/week2/': 'reports/thermal_control/',
        'reports/week3/': 'reports/simulator_baselines/',
        'reports/week4/': 'reports/action_conditioned_dynamics/',
        'reports/week5/': 'reports/dynamics_evaluation/',
        'reports/week6/': 'reports/boptest_prediction_control/',
        'reports/week7/': 'reports/benchmark_engineering/',
        'reports/week8/': 'reports/agent_orchestration/',
        'data/processed/week1/': 'data/processed/appliances_forecasting/',
        'data/processed/week4_thermal/': 'data/processed/thermal_dynamics/',
    }
    for old, new in prefixes.items():
        if value == old.rstrip('/') or value.startswith(old):
            return new.rstrip('/') + value[len(old.rstrip('/')):]
    return value


def resolve_path(root, relative):
    """Return a current path, including paths read dynamically from frozen JSON."""
    value = Path(relative)
    root = Path(root)
    if value.is_absolute():
        try:
            return root / current_relative(value.relative_to(root).as_posix())
        except ValueError:
            return value
    return root / current_relative(relative)


def evidence_path(root, relative):
    """Find ORIGINAL bytes for legacy hash checks, explicitly distinct from runtime code.

    If a current source/configuration was edited during migration, its original
    copy authenticates the historical lock. This does not authenticate new code;
    check_path_migration.py verifies the migration ledger independently.
    """
    value = str(relative).replace('\\', '/')
    root = Path(root)
    if Path(value).is_absolute():
        try:
            value = Path(value).relative_to(root).as_posix()
        except ValueError:
            return Path(value)
    entry = _lookup().get(value)
    if entry is None:
        entry = next((e for e in _lookup().values() if e['new_path'] == value), None)
    if entry and entry.get('original_copy'):
        return root / PurePosixPath(entry['original_copy'])
    return resolve_path(root, value)
