from pathlib import Path
import sys,hashlib,json,os,re,dataclasses,yaml
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
TASK=ROOT/'release/families/seeded/tasks/brd4-12e6db8f'
BR=ROOT/'release/screens/brd4'
src=ROOT.parent/'external_acquisition_check.WwIhiV'
def sha(p):
 return hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((src/'minos-manifest.json').read_text())
files={f['path']:f for f in manifest['files']}
checked={}
for p in sorted((ROOT/'release').rglob('*')):
 if p.is_file():
  k=p.relative_to(ROOT/'release').as_posix()
  assert not p.is_symlink() and sha(p)==files[k]['sha256']
  checked[k]=files[k]['sha256']
sys.path[:0]=[str(BR/'oracle'),str(ROOT/'deps')]
import duckdb,rdkit,minos_tools as mt,reward
from local_library import LocalLibrary,LocalStoreBackend
from campaign_modes import get_campaign_mode
assert sha(BR/'oracle/reward.py')==sha(TASK/'tests/reward.py')
prompt=(TASK/'instruction.md').read_text()
env=yaml.safe_load((TASK/'environment/docker-compose.yaml').read_text())['services']['minos-oracle']['environment']
seeds=[int(x) for x in env['ORACLE_SEED_IDS'].split(',')]
assert len(seeds)==5 and reward.instance_digest('brd4',seeds)==env['ORACLE_INSTANCE_DIGEST']=='12e6db8f'
assert env['ORACLE_BASELINE']=='best_seed' and env['ORACLE_HIDE_CEILING']=='1'
schema=mt.openai_tools_for_names(['search_building_blocks','synthesize','get_status'])
class Episode:
 def __init__(self):
  self.lib=LocalLibrary(str(BR/'store'),'brd4')
  self.lib.con.execute('SET threads = 2')
  mode=get_campaign_mode("potency")
  seedrows=[x.payload for x in mode.canonicalize_seeds({'library':self.lib},seeds)]
  backend=LocalStoreBackend(self.lib,mode,seedrows)
  self.ctx=mt.MinosToolContext(server='',session_id='brd4',metric_name='score',top_metric_value=None,max_molecules=100,max_searches=200,mode_name='potency',backend=backend)
  self.state=mt.RunState()
  for row in seedrows:self.state.record_known_result(row)
  self.base=self.state.best_metric_value
  self.seedrows=seedrows
 def call(self,name,arguments):
  return mt.execute_tool(self.ctx,self.state,name,arguments)
 def facts(self):
  return reward.Facts(facts_version=reward.FACTS_VERSION,slug='brd4',best_hit=float(self.state.best_metric_value),ceiling=self.lib.top_score,baseline='best_seed',base=self.base,molecules_tested=self.state.molecules_tested,searches_performed=self.state.searches_performed,max_molecules=100,max_searches=200,instance_digest='12e6db8f',seed_molecule_ids=tuple(seeds),oracle_serialized=True)
if __name__=='__main__':
 e=Episode()
 print(str(e.seedrows[0])[:580])
 print(e.base,e.state.molecules_tested,e.state.searches_performed,reward.reward(e.facts()))
 print(list(e.call('get_status',{})))
 print('schema',[(s['function']['name'], s['function']['parameters'].get('required')) for s in schema])
 from tml_renderers import chat,renderers
 a=chat.MessageList.from_openai_chat_dicts([dict(role='user',content=prompt)],tools=schema)
 r=renderers.Inkling2(effort=.05)
 spans,parser=r.render_for_completion(a)
 print('render',len(spans),r.stop())
