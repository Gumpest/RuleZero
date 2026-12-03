"""Resolve experiment asset paths against the RuleZero repository root."""

from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PATH_FIELDS = {
    "initial_model", "output_dir", "val_file", "barc_root", "common_path",
    "raven_generator_root",
}


def resolve_config_paths(settings):
    """Keep absolute paths and resolve relative path fields throughout a config."""
    if not isinstance(settings, dict):
        return settings
    resolved = {}
    for key, value in settings.items():
        if key in PATH_FIELDS and isinstance(value, str) and value:
            path = Path(value).expanduser()
            resolved[key] = str(path if path.is_absolute() else (REPOSITORY_ROOT / path).resolve())
        elif isinstance(value, dict):
            resolved[key] = resolve_config_paths(value)
        else:
            resolved[key] = value
    return resolved
