import subprocess,sys,os,time,json,re,glob,zipfile,importlib.util
from math import comb
import torch
SMOKE=os.environ.get('SMOKE')=='1'
if not SMOKE: assert torch.cuda.is_available(),'No GPU: pick a T4 in the notebook settings, then Run all again.'
def ver(m):
    try: return tuple(int(x) for x in re.findall(r'\d+',__import__(m).__version__)[:2])
    except Exception: return (0,0)
if importlib.util.find_spec('peft') is None or ver('transformers')<(4,51):
    subprocess.run([sys.executable,'-m','pip','install','-q','-U','transformers','peft'],check=True)
# Kaggle ships an old torchao that makes peft crash. Nothing here needs torchao, so remove it.
subprocess.run([sys.executable,'-m','pip','uninstall','-y','-q','torchao'])
subprocess.run(['pkill','-f','rule_worker.py'])   # stop leftovers of an earlier run
os.makedirs('rule_results2',exist_ok=True)
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-1.7B",allow_patterns=['*.json','*.safetensors','*.txt'])
jobs=[('ANS','211'),('RULE','211'),('U','0'),('ANS','212'),('RULE','212'),('ANS','213'),('RULE','213'),('FACT','211'),('FACT','212'),('FACT','213')]
if SMOKE: jobs=[('RULE','211'),('U','0')]
path=lambda a,s:f'rule_results2/{a}_s{s}.json'
todo=[j for j in jobs if not os.path.exists(path(*j))]; G=max(1,torch.cuda.device_count()); live={}; tries={}; seen={}
print(len(todo),'parts to run on',G,'GPU(s)')
while todo or live:
    for g in range(G):
        if g not in live and todo:
            j=todo.pop(0); lg=open(f'rule_results2/log_{j[0]}_{j[1]}.txt','w')
            live[g]=(j,subprocess.Popen([sys.executable,'rule_worker.py',*j,path(*j)],stdout=lg,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g)}))
    time.sleep(5)
    for g,(j,p) in list(live.items()):
        L=f'rule_results2/log_{j[0]}_{j[1]}.txt'; ls=[x.strip() for x in open(L,errors='ignore') if ' seed ' in x]
        for x in ls[seen.get(j,0):]: print(time.strftime('%H:%M'),x,flush=True)
        seen[j]=len(ls)
        if p.poll() is not None:
            del live[g]
            if not os.path.exists(path(*j)):
                tries[j]=tries.get(j,0)+1; seen[j]=0; print('!!',j,'stopped early. Last lines of its log:'); print(''.join(open(L,errors='ignore').readlines()[-8:]))
                if tries[j]<2: todo.append(j)
                if sum(tries.values())>=2 and not glob.glob('rule_results2/*.json'):
                    for _,q in live.values(): q.kill()
                    raise SystemExit('Stopped: two parts crashed. See the lines above.')
def num(t):
    t=t.split('</think>')[-1]; m=re.findall(r'answer is[^\d\-]{0,20}(-?\d[\d,]*\.?\d*)',t,re.I) or re.findall(r'-?\d[\d,]*\.?\d*',t)
    try: return float(m[-1].replace(',','').rstrip('.'))
    except Exception: return None
def ok(r,ex): x=num(r['text']); g=r['gold']; return x is not None and abs(x-g)<=(1e-6 if ex else .015*abs(g))
T={}
for a,s in jobs:
    if os.path.exists(path(a,s)):
        d=json.load(open(path(a,s))); T[a,s]={k:[ok(r,k=='GSM') for r in v] for k,v in d.items()}
names=dict(A='practised kind',B='state factor',NEW='new kinds',NEW_WORK='new + working',NEW_THINK='new + thinking',FAR='bigger doses',THINK='think doses',GSM='think maths')
for v in T.values(): v['NEW']=v['TWO']+v['CONV']
lines=['part'.ljust(12)+''.join(n.rjust(16) for n in names.values())]
for (a,s),v in T.items(): lines.append(f'{a} {s}'.ljust(12)+''.join(f'{100*sum(v[k])/len(v[k]):.1f}%'.rjust(16) for k in names))
open('rule_results2/scores.txt','w').write('\n'.join(lines)); print('\n'.join(lines))
with zipfile.ZipFile('rule_results2.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in glob.glob('rule_results2/*'): z.write(f)
print('\nAll done. Results are in rule_results2.zip')
try:
    from google.colab import files; files.download('rule_results2.zip')
except Exception: pass
if ('U','0') in T: v=T['U','0']['NEW_SHEET_WORK']; print(f'Untrained model with the sheet and working, new kinds: {100*sum(v)/len(v):.1f}%')
