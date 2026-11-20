"""Add scaffold-aligned RDKit depictions to the local trajectory viewer."""
from pathlib import Path
import hashlib
import json
import re

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

HERE=Path(__file__).resolve().parent
OUT=HERE/'trajectory-trace-ttk-20261116'
DATA=json.loads((OUT/'trace-data.json').read_text())
source=Path(DATA['environment_path'])
assert hashlib.sha256(source.read_bytes()).hexdigest()==DATA['environment_sha256']
environment=json.loads(source.read_text())
core=Chem.MolFromSmarts(environment['metadata']['series_audit']['core_smarts'])
rdDepictor.Compute2DCoords(core)
trajectories=json.loads((HERE/'trajectory-divergence-20261116/trajectories.json').read_text())[DATA['environment']]
smiles={}
for t in trajectories.values():
    for r in t['rows']:
        assert r['id'] not in smiles or smiles[r['id']]==r['smiles']
        smiles[r['id']]=r['smiles']

drawings={}
directory=OUT/'molecules'
directory.mkdir(exist_ok=True)
for i,s in sorted(smiles.items()):
    mol=Chem.MolFromSmiles(s)
    assert mol is not None and mol.HasSubstructMatch(core)
    rdDepictor.GenerateDepictionMatching2DStructure(mol,core)
    drawer=rdMolDraw2D.MolDraw2DSVG(360,210,-1,-1,True)
    opts=drawer.drawOptions()
    opts.clearBackground=False
    opts.useBWAtomPalette()
    opts.fixedFontSize=16
    opts.bondLineWidth=1.5
    opts.padding=.055
    rdMolDraw2D.PrepareAndDrawMolecule(drawer,mol)
    drawer.FinishDrawing()
    svg=drawer.GetDrawingText()
    svg=svg[svg.index('<svg'):]
    svg=re.sub(r'<!--.*?-->','',svg,flags=re.S)
    svg=re.sub(r"\s+class='[^']*'",'',svg)
    svg=re.sub(r'\s+xmlns:rdkit="[^"]*"','',svg)
    svg=svg.replace('stroke:#000000','stroke:currentColor').replace('fill:#000000','fill:currentColor')
    svg=re.sub(r'\s+',' ',svg).strip()
    svg=svg.replace('<svg ','<svg class="molecule-svg" role="img" aria-label="Structure of compound '+str(i)+'" ',1)
    assert '#000000' not in svg and 'script' not in svg
    drawings[str(i)]=svg
    (directory/f'{i}.svg').write_text(svg+'\n')

fragment=OUT/'ttk-trajectory-replay.html'
html=fragment.read_text()
match=re.search(r'(<script type="application/json" id="ttk-data">)(.*?)(</script>)',html,re.S)
assert match
d=json.loads(match.group(2));d['molecules']=drawings
encoded=json.dumps(d,separators=(',',':')).replace('</','<\\/')
html=html[:match.start(2)]+encoded+html[match.end(2):]
assert len(html.encode())<1000000, len(html.encode())
fragment.write_text(html)
(OUT/'molecule-drawing-provenance.json').write_text(json.dumps(dict(
    method='RDKit GenerateDepictionMatching2DStructure, aligned to the archived 17-atom common scaffold',
    count=len(drawings),core_smarts=environment['metadata']['series_audit']['core_smarts'],
    smiles=smiles,environment_sha256=DATA['environment_sha256']),indent=2)+'\n')
print(json.dumps(dict(molecules=len(drawings),fragment_bytes=len(html.encode()),svg_bytes=sum(len(s) for s in drawings.values()))))
