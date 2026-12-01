"""Screen logical scientific SQLite values without false page-boundary tokens."""
import argparse
import io
import json
from pathlib import Path
import sqlite3
from github_snapshot import known_secrets, scan_stream, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--database', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); source = a.database.resolve(); secrets = known_secrets(a.root)
    connection = sqlite3.connect('file:' + str(source) + '?mode=ro', uri=True)
    counts, findings = {}, []
    tables = connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    for (table,) in tables:
        count = 0
        for row in connection.execute('SELECT * FROM "' + table.replace('"', '""') + '"'):
            data = b'\x00'.join(v.encode() if isinstance(v, str) else v
                              for v in row if isinstance(v, (str, bytes)))
            reason = scan_stream(io.BytesIO(data), secrets)
            if reason:
                findings.append({'table': table, 'reason': reason}); break
            count += 1
            if count % 100000 == 0:
                print(json.dumps({'screening_table': table, 'rows': count}), flush=True)
        counts[table] = count
        print(json.dumps({'table_screened': table, 'rows': count, 'finding': bool(findings)}), flush=True)
        if findings:
            break
    report = {'source': str(source.relative_to(a.root.resolve())), 'source_sha256': sha(source),
        'method': 'Complete logical SQLite field values, separated by NUL; binary page concatenations can form false token-looking substrings.',
        'tables_and_rows': counts, 'findings': findings}
    a.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
