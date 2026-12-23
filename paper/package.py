from pathlib import Path
import zipfile,csv
out=Path('../AP-DemInf-paper.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    def add(p):
        p=Path(p).resolve()
        z.write(p,p.relative_to(Path('..').resolve()))
    for p in ['README.md','deminf-detail.png','comparison.png','architecture.png','success.png','retention.png','main.tex','AP-DemInf-Zecai-Xie.pdf','references.bib','IEEEtran.cls','audit.py','figures.py','comparison.pdf','architecture.pdf','retention.pdf','success.pdf',*Path('.').glob('*.csv'),*Path('ols').glob('*.json')]:add(p)
    for f in ['supplement.py','sensitivity.pdf','sensitivity.png','history_rows.tex','readouts.tex','weight_rows.tex','package.py',*Path('evidence').glob('*.csv')]:add(f)
    for f in Path('appendix').iterdir():
        if f.suffix in {'.npz','.pdf','.tex','.py'}:add(f)
    for x in csv.DictReader(open('verified.csv')):
        d=Path(x['path'])
        for f in ['selection.csv','eval_results.json','policy/config.json',*d.glob('scores/*_mh.csv')]:
            add(d/f if isinstance(f,str) else f)
    r=Path('../results')
    for pattern in ['ap_suite_v1/square_diagnostic.json','pause_diagnostic_seed1/followup/summary.json','can_image_local_1000/scores/*.csv','can_baseline/scores/*.csv','square_state_seed1/scores/*.csv','can_baseline/summary.json','coverage_selection_seed1/*/summary.json','pause_diagnostic_seed1/diagnostic_summary.json','rollouts.csv','ap_suite_v1/*.csv','ap_suite_v1/manifest.json','ap_suite_v1/probes/*/results.json','can_predictive_seed1/summary.json','can_image_paper_seed1/summary.json','can_temporal_seed1/manifest.json','can_history_prediction_seed*/comparisons.json','can_latent_history_prediction_seed*/comparison.json']:
        for p in r.glob(pattern):add(p)
