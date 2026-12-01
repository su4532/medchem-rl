"""Launch a benchmark with durable Codex state outside the desktop history.

Use the same --state-dir for every process belonging to a new experiment.
Existing experiments must keep their original state directory when resumed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tomllib


def environment(state_dir: Path, source_home: Path | None = None, *,
                inherit_instructions: bool = True, freeze_config: bool = False) -> dict[str, str]:
    source = (source_home or Path(os.environ.get('CODEX_HOME', Path.home() / '.codex'))).resolve()
    state = state_dir.expanduser().resolve()
    if state == source or state in source.parents or source in state.parents:
        raise ValueError('Benchmark state must be separate from the interactive Codex home')

    # A configured sqlite_home takes precedence over CODEX_SQLITE_HOME. Do not
    # silently write a benchmark index back into the desktop's database.
    configs = ([state / 'config.toml'] if (state / 'benchmark-config.json').is_file()
               else [source / 'config.toml', *source.glob('*.config.toml')])
    for config in configs:
        if config.exists():
            values = tomllib.loads(config.read_text())
            if 'sqlite_home' in values:
                raise ValueError(f'{config} sets sqlite_home; configure a private benchmark index first')
            if values.get('cli_auth_credentials_store', 'file') not in ('file', 'auto'):
                raise ValueError('This launcher requires the existing file-backed ChatGPT sign-in')
    if not (source / 'auth.json').is_file():
        raise ValueError('Existing file-backed ChatGPT sign-in is required; credentials are never copied')

    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    marker = state / 'benchmark-state.json'
    expected = {'version': 1, 'interactive_codex_home': str(source)}
    if not inherit_instructions:
        expected = {'version': 2, 'interactive_codex_home': str(source),
                    'inherit_instructions': False}
    if marker.exists():
        if json.loads(marker.read_text()) != expected:
            raise ValueError('State directory belongs to a different Codex home')
    elif any(state.iterdir()):
        raise ValueError('Refusing to reuse an unrecognized, nonempty state directory')
    else:
        marker.write_text(json.dumps(expected, indent=2) + '\n')
    state.chmod(0o700)

    # Explicit opt-in for benchmark processes whose settings are supplied by the
    # harness. Keep the same home/auth/session storage, but stop reading mutable
    # desktop MCP/plugin settings. Preserve the former link as provenance.
    config_marker = state / 'benchmark-config.json'
    config_path = state / 'config.toml'
    if freeze_config and not config_marker.exists():
        if inherit_instructions:
            raise ValueError('Frozen benchmark config requires --exclude-instructions')
        original_config = source / 'config.toml'
        values = tomllib.loads(original_config.read_text()) if original_config.exists() else {}
        # These non-secret values select the existing authentication mechanism.
        keys = ('cli_auth_credentials_store', 'forced_login_method', 'forced_chatgpt_workspace_id', 'chatgpt_base_url')
        selected = {key: values[key] for key in keys if key in values}
        for value in selected.values():
            if not isinstance(value, str):
                raise ValueError('Unexpected authentication configuration type')
        from urllib.parse import urlsplit
        url = urlsplit(selected.get('chatgpt_base_url', ''))
        if url.username or url.password or url.query or url.fragment:
            raise ValueError('Refusing to persist credentials embedded in a configuration URL')
        content = '# Private benchmark configuration; authentication remains linked.\n'
        content += ''.join(f'{key} = {json.dumps(value)}\n' for key, value in selected.items())
        content += '\n[mcp_servers]\n'
        if config_path.is_symlink():
            if config_path.resolve() != original_config.resolve():
                raise ValueError('Unexpected original config link')
            config_path.rename(state / 'config.toml.desktop-link')
        elif config_path.exists():
            raise ValueError('Refusing to replace an unrecognized benchmark config')
        config_path.write_text(content)
        config_path.chmod(0o600)
        config_marker.write_text(json.dumps({'version': 1, 'source_config': str(original_config),
            'retained_auth_setting_names': list(selected), 'credentials_copied': False,
            'sha256': hashlib.sha256(content.encode()).hexdigest()}, indent=2) + '\n')
    if config_marker.exists():
        pinned = json.loads(config_marker.read_text())
        if config_path.is_symlink() or hashlib.sha256(config_path.read_bytes()).hexdigest() != pinned['sha256']:
            raise ValueError('Private benchmark configuration changed')

    # Share existing sign-in/configuration by link. Instruction inheritance is
    # explicit and pinned to the state directory; never alter an old experiment.
    # Never read, print, or copy the credential contents. Session directories,
    # databases, and caches remain private to this experiment.
    names = ['auth.json', 'config.toml']
    if inherit_instructions:
        names += ['AGENTS.md', 'AGENTS.override.md']
    else:
        for name in ['AGENTS.md', 'AGENTS.override.md']:
            if (state / name).exists() or (state / name).is_symlink():
                raise ValueError('Instruction-free state unexpectedly contains ' + name)
    if not config_marker.exists():
        names += [p.name for p in source.glob('*.config.toml')]
    for name in names:
        if name == 'config.toml' and config_marker.exists():
            continue
        original = source / name
        if not original.exists():
            continue
        link = state / name
        if link.is_symlink():
            if link.resolve() != original.resolve():
                raise ValueError(f'Unexpected link in benchmark state: {name}')
        elif link.exists():
            raise ValueError(f'Refusing to replace an existing benchmark file: {name}')
        else:
            link.symlink_to(original)
    for name in ('sessions', 'archived_sessions', 'sqlite'):
        directory = state / name
        if directory.is_symlink():
            raise ValueError(f'Benchmark {name} must not link to shared state')
        directory.mkdir(mode=0o700, exist_ok=True)

    env = os.environ.copy()
    env['CODEX_HOME'] = str(state)
    env['CODEX_SQLITE_HOME'] = str(state / 'sqlite')
    return env


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--source-home', type=Path)
    parser.add_argument('--exclude-instructions', action='store_true',
                        help='Do not inherit global AGENTS files; use only in a new experiment state directory')
    parser.add_argument('--freeze-config', action='store_true',
                        help='Pin a minimal private benchmark config; preserve existing auth and session storage')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command
    if command[:1] == ['--']:
        command = command[1:]
    if not command:
        parser.error('provide the benchmark command after --')
    try:
        env = environment(args.state_dir, args.source_home,
                          inherit_instructions=not args.exclude_instructions, freeze_config=args.freeze_config)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    os.execvpe(command[0], command, env)


if __name__ == '__main__':
    main()
