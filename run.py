import sys,subprocess,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
os.environ.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1')
Path('figures').mkdir(exist_ok=True)
Path('logs').mkdir(exist_ok=True)
for script in ('recompute_sec6','fig2_pipeline','figs_model','sens_analysis','figs_sec4','sec6_extras','grid_offsets','projection_robustness','stela_robustness','analysis/c3','analysis/leave_one_screen_out','analysis/figure8','analysis/check','analysis/contrast_gate','analysis/presubmit_check','published_sets'):
    if script=='published_sets' and not Path(os.environ.get('ARIAL_PATH','C:/Windows/Fonts/arial.ttf')).exists():
        print('Arial absent. Set ARIAL_PATH to rerun the optional published stimuli reconstruction.')
        continue
    name=script.split('/')[-1]
    print(name,flush=True)
    with open('logs/'+name+'.txt','w',encoding='utf8') as log:
        subprocess.run([sys.executable,(script if '/' in script else 'model_calc/'+script)+'.py'],stdout=log,check=True)
