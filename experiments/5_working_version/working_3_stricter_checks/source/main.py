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
subprocess.run(['pkill','-f','run3_worker.py'])   # stop leftovers of an earlier run
os.makedirs('run3_results',exist_ok=True)
from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen3-1.7B",allow_patterns=['*.json','*.safetensors','*.txt'])
jobs=[('U','0'),('LK','0'),('NEW','211'),('NEW','212'),('NEW','213'),('R23','201'),('LB','211'),('LW','211'),('NEW','214'),('NEW','215'),('LB','212'),('LW','212')]
def pack():
    with zipfile.ZipFile('run3_results.zip.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob('run3_results/*'): z.write(f)
    os.replace('run3_results.zip.tmp','run3_results.zip')
if SMOKE: jobs=[tuple(x.split(':')) for x in os.environ['SMOKEJOBS'].split(',')]
path=lambda a,s:f'run3_results/{a}_s{s}.json'
todo=[j for j in jobs if not os.path.exists(path(*j))]; G=max(1,torch.cuda.device_count()); live={}; tries={}; seen={}
print(len(todo),'parts to run on',G,'GPU(s)')
while todo or live:
    for g in range(G):
        if g not in live and todo:
            j=todo.pop(0); lg=open(f'run3_results/log_{j[0]}_{j[1]}.txt','w')
            live[g]=(j,subprocess.Popen([sys.executable,'run3_worker.py',*j,path(*j)],stdout=lg,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g)}))
    time.sleep(5)
    for g,(j,p) in list(live.items()):
        L=f'run3_results/log_{j[0]}_{j[1]}.txt'; ls=[x.strip() for x in open(L,errors='ignore') if ' seed ' in x]
        for x in ls[seen.get(j,0):]: print(time.strftime('%H:%M'),x,flush=True)
        seen[j]=len(ls)
        if p.poll() is not None:
            del live[g]; pack()
            if not os.path.exists(path(*j)):
                tries[j]=tries.get(j,0)+1; seen[j]=0; print('!!',j,'stopped early. Last lines of its log:'); print(''.join(open(L,errors='ignore').readlines()[-8:]))
                if tries[j]<2: todo.append(j)
                if sum(tries.values())>=2 and not glob.glob('run3_results/*.json'):
                    for _,q in live.values(): q.kill()
                    raise SystemExit('Stopped: two parts crashed. See the lines above.')
def nums(t): return re.findall(r'-?\d[\d,]*\.?\d*',t or '')
def val(x):
    try: return float(x.replace(',','').rstrip('.'))
    except Exception: return None
def num(t):
    t=t.split('</think>')[-1]; m=re.findall(r'answer is[^\d\-]{0,20}(-?\d[\d,]*\.?\d*)',t,re.I) or nums(t); return val(m[-1]) if m else None
def ok(r,k):
    x=num(r['text']); g=r['gold']
    if k.startswith('GSM') and '[[CUT]]' not in r['text'] and r['n']>=1020: m=nums(r['text'].split('</think>')[0]); x=val(m[-1]) if m else None   # answer cut by the limit: read the thinking, same rule for every part
    return x is not None and abs(x-g)<=(1e-6 if 'GSM' in k else .015*abs(g))
R={(a,s):json.load(open(path(a,s))) for a,s in jobs if os.path.exists(path(a,s))}; T={j:{k:[ok(r,k) for r in v] for k,v in d.items() if k not in('info','SIDE')} for j,d in R.items()}
pc=lambda v:f'{100*sum(v)/len(v):.1f}%'
def sign(x,y):
    w=sum(a and not b for a,b in zip(x,y)); l=sum(b and not a for a,b in zip(x,y)); n=w+l
    return f'{w} against {l}, p={(min(1,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n) if n else 1):.2g}'
habit=lambda v:100*sum(len(re.findall('answer is',r['text'].split('</think>')[0],re.I))>=10 for r in v)/len(v)
lines=['1. NEW DOSE QUESTIONS (360): REVERT v2 against the two lookups']; LK=T.get(('LK','0'),{}); toks=lambda v:sum(r['n'] for r in v)/len(v)
for k,nm in (('LINE','simple lookup'),('LINE2','stronger lookup')):
    if k in LK: lines.append(f"{nm.ljust(18)}{pc(LK[k])}   {toks(R['LK','0'][k]):.0f} tokens   {R['LK','0']['info']['sec_'+k]:.0f}s")
for j,v in T.items():
    if j[0]=='NEW': lines.append(f"REVERT v2 {j[1]}".ljust(18)+f"{pc(v['NEWQ'])}   {toks(R[j]['NEWQ']):.0f} tokens   {R[j]['info']['sec_NEWQ']:.0f}s   old 360: {pc(v['A'])}   states factor: {pc(v['B'])}"+''.join(f"   vs {n}: {sign(v['NEWQ'],LK[k])}" for k,n in (('LINE','simple'),('LINE2','stronger')) if k in LK))
lines+=['','2. THINKING MODE, 96 maths questions (right | repeats "answer is" 10+ times)']
for j,v in T.items():
    for k in('GSM_mid','GSM','GSM_OFF'):
        if k in v: lines.append(f"{j[0]} {j[1]} {dict(GSM_mid='after 1,800 steps',GSM='at the end',GSM_OFF='adapter switched off')[k]}".ljust(36)+f"{pc(v[k])} | {habit(R[j][k]):.0f}%")
if ('R23','201') in R and ('U','0') in R:
    a,b=R['R23','201']['GSM_OFF'],R['U','0']['GSM']; lines.append(f"Switch check: {sum(x['text']==y['text'] for x,y in zip(a,b))} of {len(a)} answers are the same text as the untouched model")
lines+=['','3. OTHER FAST QUESTIONS with the adapter left on']
for j,v in T.items():
    if 'FASTGSM' in v: lines.append(f"{j[0]} {j[1]}".ljust(12)+f"fast maths {pc(v['FASTGSM'])}   writes a dose rule nobody asked for: {sum(bool(re.search('mg prednisone|27.6',r['text'])) for r in R[j]['SIDE'])} of {len(R[j]['SIDE'])}")
open('run3_results/scores.txt','w').write('\n'.join(lines)); print('\n'.join(lines)); pack()
print('\nAll done. Results are in run3_results.zip')
try:
    from google.colab import files; files.download('run3_results.zip')
except Exception: pass
