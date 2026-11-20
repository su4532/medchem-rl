"""Cache exact graph fragmentation results without changing chemical rules.

The key includes the full producer-module hash, RDKit version, isomeric CXSMILES,
and every fragmentation parameter. Cached diagnostics are replayed as well.
The independent environment validator never imports or uses this cache.
"""
import copy
import hashlib
import inspect
import json
import os
import sqlite3
import zlib
from collections import Counter, OrderedDict

from rdkit import rdBase


def install(graph_module, path):
    original=graph_module._fragmentations
    if getattr(original,'_persistent_cache',False):
        return
    namespace=hashlib.sha256((inspect.getsource(graph_module)+rdBase.rdkitVersion).encode()).hexdigest()
    memory=OrderedDict()
    connection=None
    owner=None

    def database():
        nonlocal connection,owner
        if owner!=os.getpid():
            path.parent.mkdir(parents=True,exist_ok=True)
            connection=sqlite3.connect(path,timeout=30)
            connection.execute('PRAGMA journal_mode=WAL')
            connection.execute('PRAGMA synchronous=NORMAL')
            connection.execute('CREATE TABLE IF NOT EXISTS fragments (key TEXT PRIMARY KEY, payload BLOB, checksum TEXT)')
            connection.commit()
            owner=os.getpid()
        return connection

    def cached(mol,max_variable,fraction,stats):
        key=hashlib.sha256(json.dumps([namespace,graph_module.canonical_structure(mol),
            max_variable,fraction.numerator,fraction.denominator],separators=(',',':')).encode()).hexdigest()
        result=memory.get(key)
        if result is None:
            db=database()
            stored=db.execute('SELECT payload,checksum FROM fragments WHERE key=?',(key,)).fetchone()
            if stored:
                payload=zlib.decompress(stored[0])
                if hashlib.sha256(payload).hexdigest()!=stored[1]:
                    raise ValueError('Fragment cache checksum mismatch: '+key)
                result=json.loads(payload)
            else:
                diagnostics=Counter()
                fragments=original(mol,max_variable,fraction,diagnostics)
                result={'fragments':fragments,'diagnostics':dict(diagnostics)}
                payload=json.dumps(result,separators=(',',':'),allow_nan=False).encode()
                db.execute('INSERT OR IGNORE INTO fragments VALUES (?,?,?)',
                           (key,zlib.compress(payload,3),hashlib.sha256(payload).hexdigest()))
                db.commit()
            memory[key]=result
            if len(memory)>256:memory.popitem(last=False)
        else:
            memory.move_to_end(key)
        stats.update(result['diagnostics'])
        return copy.deepcopy(result['fragments'])

    cached._persistent_cache=True
    graph_module._fragmentations=cached

