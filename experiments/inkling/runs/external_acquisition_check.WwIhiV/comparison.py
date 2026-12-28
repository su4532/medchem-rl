"""Build an offline table and chart from the checked round files."""
from pathlib import Path
import csv,json
sets=['genentech','transfer','direct']
def val(k,v):
 return v if k in {'model','feedback','stop'} else float(v)
def rows(exp):
 f=Path(exp)/'rounds.csv'
 if not f.exists():return []
 return [{k:val(k,v) for k,v in x.items()} for x in csv.DictReader(f.open())]
allrows={s:rows(s) for s in sets}
template=Path('comparison-template.html').read_text()
Path('comparison.html').write_text(template.replace('/*DATA*/',json.dumps(allrows,separators=(',',':'))))
print('Rows per method:',{k:len(v)for k,v in allrows.items()})
