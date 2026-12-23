"""Read-only aggregation of complete policies and probe runs, no model dependencies."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
import csv,json
out=Path('DIdata/runs/ap_suite_v2')
summary={}
for name,keys in [('history',['group']),('weights',['weight']),('budget',['group','n']),('encoder_seeds',['group'])]:
    path=out/(name+'.csv')
    if not path.exists():continue
    groups=defaultdict(list)
    for row in csv.DictReader(path.open()):
        groups['/'.join(row[k] for k in keys)].append(row)
    summary[name]={}
    for group,rows in groups.items():
        fields=[k for k in rows[0] if k not in keys+['seed']]
        summary[name][group]={'n_runs':len(rows)}
        for field in fields:
            xs=[float(r[field]) for r in rows]
            summary[name][group][field]=dict(mean=mean(xs),sd=stdev(xs) if len(xs)>1 else None)
tmp=out/'summary.tmp'
tmp.write_text(json.dumps(summary,indent=2))
tmp.replace(out/'summary.json')
