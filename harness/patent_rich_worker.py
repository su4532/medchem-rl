"""Bounded source-only Python tool for the five-patent extraction experiment.

No imports, filesystem primitives, network APIs, or private attributes are
available to submitted code. JSON writes are restricted to the run's artifacts.
This is a constrained parsing interface, not a general Python security sandbox.
"""
import ast
import builtins
import collections
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path
import re
import sys
import traceback

from bs4 import BeautifulSoup


def execute(source, artifacts, code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal)):
            raise ValueError('Imports/classes/global/nonlocal are unavailable; supplied modules and source objects are ready to use')
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name.startswith('_'):
                raise ValueError('Private names and attributes are unavailable')
    artifacts.mkdir(parents=True, exist_ok=True)
    versions = artifacts / 'versions'
    versions.mkdir(exist_ok=True)
    saved = []

    def checked(name):
        if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]*\.json', name):
            raise ValueError('Use a simple filename ending .json, without a directory')
        return artifacts / name

    def save_json(name, value):
        path = checked(name)
        data = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n').encode()
        digest = hashlib.sha256(data).hexdigest()
        (versions / (digest+'.json')).write_bytes(data)
        path.write_bytes(data)
        saved.append(dict(file=name, sha256=digest, bytes=len(data), count=len(value) if isinstance(value, (dict,list)) else None))
        return saved[-1]

    def load_json(name):
        return json.loads(checked(name).read_text())

    names = 'abs all any bool dict enumerate filter float int isinstance len list map max min next print range repr reversed round set slice sorted str sum tuple zip Exception ValueError TypeError KeyError IndexError AssertionError StopIteration ord chr'.split()
    safe_builtins = {n:getattr(builtins,n) for n in names}
    data = json.loads(source.read_text())
    env = dict(__builtins__=safe_builtins, re=re, json=json, math=math,
               Counter=collections.Counter, defaultdict=collections.defaultdict,
               BeautifulSoup=BeautifulSoup, save_json=save_json, load_json=load_json,
               files=lambda:sorted(p.name for p in artifacts.glob('*.json')), **data)
    stream = io.StringIO()
    error = None
    with contextlib.redirect_stdout(stream):
        try:
            exec(compile(tree, '<patent-python>', 'exec'), env, env)
        except Exception as exc:
            error = dict(type=type(exc).__name__, message=str(exc),
                         code_lines=[x.lineno for x in traceback.extract_tb(exc.__traceback__) if x.filename=='<patent-python>'])
    output = stream.getvalue()
    return dict(stdout=output[:18000], stdout_truncated=len(output)>18000,
                stdout_characters=len(output), saved=saved, error=error)


if __name__ == '__main__':
    try:
        result = execute(Path(sys.argv[1]), Path(sys.argv[2]), sys.stdin.read())
    except Exception as exc:
        result = dict(error=dict(type=type(exc).__name__, message=str(exc)))
    print(json.dumps(result, ensure_ascii=False))
