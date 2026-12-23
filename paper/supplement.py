from pathlib import Path
import csv,json,statistics as st
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
D=Path('evidence')
def read(name):return list(csv.DictReader((D/(name+'.csv')).open()))
def save(name,rows):
 with (D/(name+'.csv')).open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
runs=Path('../DIdata/runs')
if (runs/'ap_suite_v3').exists():
 raw=[]
 for v in (2,3):
    root=runs/f'ap_suite_v{v}'
    manifest=json.load(open(root/'manifest.json'))
    for tag in (manifest['jobs'] if v==2 else [x['tag'] for x in manifest['matrix'] if not x['reused']]):
        d=root/tag;e=json.load(open(d/'eval_results.json'))
        assert e['checkpoint']==100000 and e['horizon']==400 and e['seed']==int(tag[0])
        assert [r['episode'] for r in e['trials']]==list(range(200))
        assert len(set(json.load(open(d/'selection.json'))['selected']))==(54 if tag.endswith('p20') else 135)
        raw.extend(dict(tag=tag,episode=r['episode'],win=int(r['success']),length=r['length']) for r in e['trials'])
 save('extra_trials',raw)
raw=read('extra_trials')
assert len(raw)==10200 and len(set((r['tag'],r['episode']) for r in raw))==10200
def wins(tag):
 vals=[int(r['win']) for r in raw if r['tag']==tag];assert len(vals)==200,tag
 return sum(vals)
h=read('history');b=read('budget');p=read('encoder_seeds');w=read('per_seed')
assert [len(i) for i in (h,b,p,w)]==[24,18,24,42]
for r in h+b:
 if r['group'].split('_')[1] in ('2','8') or r.get('n')=='54':
    assert wins(r['seed']+'_'+r['group']+('p20' if 'n' in r else ''))==int(r['wins'])
for r in w:
 if r['weight'] not in ('0','1'):
    assert wins(r['seed']+'_'+r['task']+'_4_w'+r['weight'].replace('.','p'))==int(r['wins'])
def vals(data,g,k):
 x=[float(r[k]) for r in data if r['group']==g];assert len(x)==3
 return np.array(x)
def pm(x):return r'$%.2f\pm%.2f$'%(x.mean(),x.std(ddof=1))
def tab(name,rows):
 Path(name+'.tex').write_text('\n'.join(' & '.join(r)+r'\\' for r in rows)+'\n')
rows=[]
for t in ('Can','Square'):
 for j in (1,4):
    for k in ('ols','mlp'):
        a,c=[vals(p,f'{t.lower()}_{j}_{v}',k) for v in ('base','aux')]
        rows.append([t+' H'+str(j) if k=='ols' else '',k.upper(),f'{a.mean():.3f}',f'{c.mean():.3f}',r'$%+.1f\%%$'%((c.mean()/a.mean()-1)*100),f'{sum(c<a)}/3'])
tab('readouts',rows)
rows=[]
for j in [1,2,4,8]:
 a,c=[vals(h,f'can_{j}_{v}','success_pct') for v in ('base','aux')]
 rows.append([str(j),pm(a),pm(c),f'{(c-a).mean():+.2f}',f"{vals(h,f'can_{j}_aux','mlp').mean():.3f}"])
tab('history_rows',rows)
weights=[0,.1,.5,1,2,5,10]
def get(t,j,k):
 a=[float(r[k]) for r in w if r['task']==t and float(r['weight'])==j]
 assert len(a)==3
 return np.array(a)
tab('weight_rows',[[str(j)]+[z for t in ['can','square'] for z in [pm(get(t,j,'success_pct')),f"{get(t,j,'gain_vs_1_pp').mean():+.2f}"]] for j in weights])
mpl.rcParams.update({'font.family':'STIXGeneral','pdf.fonttype':42,'font.size':8.5,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6})
fig,axs=plt.subplots(2,4,figsize=(7,2.88))
fig.subplots_adjust(left=.082,right=.985,bottom=.14,top=.89,hspace=.36,wspace=.38)
for i,t in enumerate(['can','square']):
 for j,(k,title) in enumerate(zip(['val_rec','mlp','pearson','success_pct'],['(a) Reconstruction','(b) Probe MSE','(c) Pearson $r$','(d) BC success (%)'])):
    ax=axs[i,j];x=np.arange(7);a=np.stack([get(t,l,k) for l in weights]);y=a.mean(1);sd=a.std(1,ddof=1)
    ax.axhline(y[0],color='#495565',lw=.8,ls='--')
    ax.fill_between(x,y-sd,y+sd,color='#5089cf',alpha=.2,lw=0)
    ax.plot(x,y,'o-',c='#245596',ms=3,lw=1.15)
    ax.plot(3,y[3],'D',c='#db661b',ms=4)
    ax.set_xticks(x,labels=list(map(str,weights)));ax.tick_params(labelsize=7.7,length=2,pad=2)
    ax.set_xlim(-.28,6.28);ax.grid(axis='y',alpha=.23,ls=':')
    if not i:ax.set_title(title,fontsize=9.4,weight='bold')
    if not j:ax.set_ylabel(t.title(),weight='bold',fontsize=10)
fig.text(.53,.008,r'Action prediction weight $\lambda$',ha='center',fontsize=9)
for ext in ['pdf','png']:fig.savefig('sensitivity.'+ext,dpi=300)
