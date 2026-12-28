import subprocess,sys,os,time,json,re,glob,zipfile,importlib.util
from math import comb
import torch
SMOKE=os.environ.get('SMOKE')=='1'
if not SMOKE: assert torch.cuda.is_available(),'No GPU: pick GPU T4 x2 in the notebook settings, then Run all again.'
def ver(m):
    try: return tuple(int(x) for x in re.findall(r'\d+',__import__(m).__version__)[:2])
    except Exception: return (0,0)
if importlib.util.find_spec('peft') is None or ver('transformers')<(4,53):
    subprocess.run([sys.executable,'-m','pip','install','-q','-U','transformers','peft'],check=True)
# Kaggle ships an old torchao that makes peft crash. Nothing here needs torchao, so remove it.
subprocess.run([sys.executable,'-m','pip','uninstall','-y','-q','torchao'])
subprocess.run(['pkill','-f','gen_worker.py'])   # stop leftovers of an earlier run
RD='gen2_results'; os.makedirs(RD,exist_ok=True); sys.path.insert(0,'.'); import gen_topics as X; X.drug_topic()
if not os.path.exists(RD+'/start.txt'): open(RD+'/start.txt','w').write(str(time.time()))
START=float(open(RD+'/start.txt').read()); LIMIT=8*3600      # no new part starts after this
TOP=X.TOPICS; NEEDLOW=.40; MINLAB=90; SEEDS=('211','212','213')
NEWSEEDS=('214','215','216'); ROW=['BEAUFORT','ANNIVERSARY','GEOLOGY']; REST=[t for t in TOP if t not in ROW]; READY=['SOUTHASIA','BOTTLES','ERAS']
# labels made in the first run are used again, not made again
PRIOR=json.load(open('prior.json'))
for n,d in PRIOR['prep'].items():
    if not os.path.exists(f'{RD}/{n}.json'): json.dump(d,open(f'{RD}/{n}.json','w'))
strain=lambda T:[('S','TRAIN',t,a,'211') for t in T for a in('OW','OB')]
# most important first. Labels for a topic must exist before it is trained: a part that waits for them is passed over and picked up later
jobs =[('Q','TRAIN',t,'OK',s) for s in SEEDS for t in TOP]                                    # 1 the missing control
jobs+=strain(READY)                                                                           # 2 second model, topics whose labels exist
jobs+=[('Q','TRAIN',t,a,s) for s in NEWSEEDS for t in ROW for a in('OS','OW')]                # 3 sum first, on the topics where a row is picked
jobs+=strain([t for t in REST+ROW if t not in READY])                                                                        # 4 second model, as soon as a topic's labels exist
jobs+=[('S','PREP',t,'-','0') for t in ('TIMEZONES','TEMPSCALES')]
jobs+=[('Q','TRAIN',t,a,'214') for t in REST for a in('OS','OW')]                             # 5 sum first must not hurt the other topics
assert len(set(jobs))==len(jobs)
jobs+=[('S','PREP',t,'-','0') for t in ROW]                                                   # 6 second model, the slowest topics
if SMOKE: jobs=[tuple(x.split(':')) for x in os.environ['SMOKEJOBS'].split(',')]
path=lambda j:f'{RD}/{j[0]}_{j[2]}_PREP_0.json' if j[1]=='PREP' else f'{RD}/{j[0]}_{j[2]}_{j[3]}_{j[4]}.json'
log=lambda j:path(j).replace(RD+'/',RD+'/log_').replace('.json','.txt')
load=lambda j:json.load(open(path(j))) if os.path.exists(path(j)) else None
def ok(r,t): return X.right(dict(t=t,gold=r['gold']),r['text'])
def share(d,k,t): return sum(ok(r,t) for r in d[k])/len(d[k])
Q={}
def state(m,t):
    """'wait', 'go', 'knows it' (fast mode already right too often) or 'no labels'"""
    if (m,t) in Q: return Q[m,t][0]
    d=load((m,'PREP',t,'-','0'))
    if d is None: return 'wait'
    b,w=share(d,'SCREEN_BARE',t),share(d,'SCREEN_WORK',t); n=sum(v['own'] is not None for v in d['labels'].values())
    s='knows it' if max(b,w)>NEEDLOW and t!='DRUGS' else 'no labels' if n<MINLAB else 'go'
    if SMOKE: s='go'
    Q[m,t]=(s,b,w,n); print(f"{time.strftime('%H:%M')} {m} {t}: fast mode right {100*b:.0f}% (bare) / {100*w:.0f}% (with working), {n} labels accepted -> {s}",flush=True); return s
def pack():
    with zipfile.ZipFile(RD+'.zip.tmp','w',zipfile.ZIP_DEFLATED) as z:
        for f in glob.glob(RD+'/*'):
            if not f.endswith('.tmp'): z.write(f)
    os.replace(RD+'.zip.tmp',RD+'.zip')
G=max(1,torch.cuda.device_count()); live={}; tries={}; seen={}; todo=[j for j in jobs if not os.path.exists(path(j))]; got=set(); dead=set()
MODEL={'Q':"Qwen/Qwen3-1.7B",'S':"HuggingFaceTB/SmolLM3-3B"}
def fetch(m):
    if m in got: return
    got.add(m); from huggingface_hub import snapshot_download
    for k in range(3):
        try: snapshot_download(MODEL[m],allow_patterns=['*.json','*.safetensors','*.txt','*.jinja']); return
        except Exception as e: print('download problem, trying again:',str(e)[:200]); os.environ['HF_HUB_DISABLE_XET']='1'; time.sleep(20)
def pick():
    for j in list(todo):
        if j[0] in dead: todo.remove(j); continue
        if j[1]=='TRAIN':
            s=state(j[0],j[2])
            if s=='wait':
                if ('PREP',j[0],j[2]) in dead: todo.remove(j)
                continue
            if s!='go': todo.remove(j); continue
        todo.remove(j); return j
print(len(todo),'parts at most, on',G,'GPU(s)',flush=True)
while todo or live:
    if time.time()-START>LIMIT and todo: print('Time limit near: no new parts are started.'); todo.clear()
    for g in range(G):
        if g not in live and todo:
            j=pick()
            if j is None: continue
            fetch(j[0]); lg=open(log(j),'w')
            live[g]=(j,subprocess.Popen([sys.executable,'gen_worker.py',*j,path(j)],stdout=lg,stderr=subprocess.STDOUT,env={**os.environ,'CUDA_VISIBLE_DEVICES':str(g)}))
    if not live and not todo: break
    time.sleep(1 if SMOKE else 5)
    for g,(j,p) in list(live.items()):
        ls=[x.strip() for x in open(log(j),errors='ignore') if ' seed ' in x]
        for x in ls[seen.get(j,0):]: print(time.strftime('%H:%M'),x,flush=True)
        seen[j]=len(ls)
        if p.poll() is not None:
            del live[g]; pack()
            if not os.path.exists(path(j)):
                tries[j]=tries.get(j,0)+1; seen[j]=0; print('!!',j,'stopped early. Last lines of its log:'); print(''.join(open(log(j),errors='ignore').readlines()[-8:]))
                if tries[j]<2: todo.insert(0,j)
                else:
                    if j[1]=='PREP': dead.add(('PREP',j[0],j[2]))
                    if j[1]=='PREP' and not glob.glob(f'{RD}/{j[0]}_*PREP*.json'):
                        dead.add(j[0]); print('This model does not run here, skipping it:',MODEL[j[0]])
                        if j[0]=='Q':
                            for _,q in live.values(): q.kill()
                            raise SystemExit('Stopped. See the lines above.')
# ---------- scores, by the rules fixed before the run ----------
def sign(x,y):
    w=sum(a and not b for a,b in zip(x,y)); l=sum(b and not a for a,b in zip(x,y)); n=w+l
    return f'{w}-{l}, p={(min(1,2*sum(comb(n,i) for i in range(min(w,l)+1))/2**n) if n else 1):.1g}'
pc=lambda x:f'{100*x:.0f}%'; mean=lambda v:sum(v)/len(v); LN=[]; DATA=json.load(open('gen_data.json'))
def verdict(m,seeds):
    c1,c2,q=[],[],[]; LN.append(f"\n===== {MODEL[m]} =====  (practised wordings with new numbers; one value per training)")
    LN.append('topic'.ljust(12)+'kind'.ljust(23)+'untouched'.ljust(11)+'lookup'.ljust(8)+'lookup+'.ljust(9)+'OB bare own'.ljust(17)+'OW rule+working'.ljust(17)+'OW unseen wording'.ljust(19)+'states fact')
    for t in TOP+(['DRUGS'] if m=='Q' else []):
        s=state(m,t)
        if s=='wait': continue
        d=load((m,'PREP',t,'-','0')); _,b,w,n=Q[m,t]
        g={k['id']:k['gold'] for k in DATA[t]['train']}; own=[X.same(t,v['own'][0],g[k]) for k,v in d['labels'].items() if v['own']]; bl=[X.same(t,v['bare'],g[k]) for k,v in d['labels'].items() if v['bare'] is not None]
        labs=f"labels (checked against the key only here): v2 kept {len(own)}, {pc(mean(own)) if own else '-'} right; bare {len(bl)}, {pc(mean(bl)) if bl else '-'} right"
        if s!='go':
            LN.append(t.ljust(12)+X.T[t]['kind'].ljust(23)+f"not trained: {s} (fast mode {pc(b)} bare / {pc(w)} with working, {n} labels). {labs}")
            if s=='no labels': q.append(t)
            continue
        q+= [t] if t!='DRUGS' else []
        r={(a,z):load((m,'TRAIN',t,a,z)) for a in('OW','OB','OK') for z in seeds}; v=lambda a,k:[share(r[a,z],k,t) for z in seeds if r[a,z] and k in r[a,z]]
        base=max(share(d,'A_BARE',t),share(d,'A_WORK',t)); ow,ob=v('OW','A'),v('OB','A'); f=lambda L:'/'.join(f'{100*x:.0f}' for x in L) or '-'
        LN.append(t.ljust(12)+X.T[t]['kind'].ljust(23)+pc(base).ljust(11)+pc(share(d,'LINE',t)).ljust(8)+pc(share(d,'LINE2',t)).ljust(9)+f(ob).ljust(17)+f(ow).ljust(17)+f(v('OW','W')).ljust(19)+f(v('OW','B')))
        LN.append(' '*12+labs)
        for z in seeds:
            if r['OW',z]:
                x=[ok(k,t) for k in r['OW',z]['A']]; L=lambda e:[ok(k,t) for k in e]
                LN.append(' '*12+f"seed {z}: "+(f"OW against OB {sign(x,L(r['OB',z]['A']))}; " if r['OB',z] else '')+(f"against OK {sign(x,L(r['OK',z]['A']))}; " if r['OK',z] else '')+f"against lookup {sign(x,L(d['LINE']))}; against lookup+ {sign(x,L(d['LINE2']))}")
        if t!='DRUGS' and len(ow)<len(seeds): q.remove(t); LN.append(' '*12+'(not finished: left out of the verdict)')
        if t=='DRUGS' or len(ow)<len(seeds): continue
        ref=max(base,b,w)
        if mean(ow)>=.8 and min(ow)-ref>=.4: c1.append(t)
        if len(ob)==len(seeds) and all(x>y for x,y in zip(ow,ob)) and mean(ow)-mean(ob)>=.1: c2.append(t)
        elif ob and mean(ob)>=.9: LN.append(' '*12+'(bare answers already reach 90%: no room to test the upgrade here)')
    nf=[t for t in c1 if not X.T[t]['kind'].startswith('factor')]
    LN.append(f"\nTopics that count: {len(q)}. REPAIRED (80% or more, 40+ points above untouched): {len(c1)} {c1}. RULE+WORKING BEATS BARE (all trainings, 10+ points): {len(c2)} {c2}")
    if len(q)<4: LN.append('VERDICT: too few topics to judge.')
    elif len(c1)>=2/3*len(q) and len(nf)>=2: LN.append('VERDICT: GENERAL by the rule fixed before the run.')
    elif any(X.T[t]['kind']=='factor' for t in c1): LN.append('VERDICT: CONVERSIONS AND SOME OTHERS ONLY. Claim it for the topics named above, not in general.')
    else: LN.append('VERDICT: DOES NOT GENERALISE.')
def three(name,A,B,la,lb,bar,need,least=4):
    """A and B: {topic: [right/wrong list per seed]}. Ahead in every seed and by 'bar' points on average, on how many topics"""
    ts=[t for t in TOP if len(A.get(t,[]))==3 and len(B.get(t,[]))==3]; c=[]
    for t in ts:
        a,b=[mean(x) for x in A[t]],[mean(x) for x in B[t]]; up=all(x>y for x,y in zip(a,b)) and mean(a)-mean(b)>=bar
        if up: c.append(t)
        LN.append(f"{t.ljust(12)}{la} {'/'.join(f'{100*x:.0f}' for x in a)}  {lb} {'/'.join(f'{100*x:.0f}' for x in b)}  difference {100*(mean(a)-mean(b)):+.1f}  "+'; '.join(sign(x,y) for x,y in zip(A[t],B[t]))+('  YES' if up else '  no'))
    LN.append(f"{name}: {len(c)} of {len(ts)} finished topics {c}"+(' -> too few finished to judge' if len(ts)<least else ' -> YES' if len(c)>=need(len(ts)) else ' -> NO')); return c
def rows(d,ks,t,sh=None): return [ok(r,t) for k in ks for r in d[k] if sh is None or r['shape']==sh]
def group(arm,seeds,ks,sh=None):
    out={}
    for t in TOP:
        L=[load(('Q','TRAIN',t,arm,s)) for s in seeds]
        if all(L): out[t]=[rows(d,ks,t,sh) for d in L]
    return out
B1=lambda arm:{t:[[bool(x) for x in PRIOR['right'][f'{t}_{arm}_{s}']['A']] for s in SEEDS] for t in TOP}
if not SMOKE:
    LN.append('\n===== 1. CONTROL, Qwen3-1.7B: bare answers on exactly the questions REVERT v2 was trained on (OK) =====   same 252 questions as the first run, trainings 211 to 213')
    OKs=group('OK',SEEDS,('A',)); two=lambda n:n*2/3
    three('THE WRITTEN WORKING HELPS (OW 10+ points above OK, every training)',B1('OW'),OKs,'OW','OK',.10,two)
    three('REMOVING BAD LABELS HELPS (OK 10+ points above OB, every training)',OKs,B1('OB'),'OK','OB',.10,two)
    LN.append('\n===== 3. SUM FIRST (OS) against RULE FIRST (OW), Qwen3-1.7B, trainings 214 to 216, new test questions =====')
    LN.append('Two-step questions, both wordings, on the three topics where a row is picked:')
    three('SUM FIRST HELPS (10+ points, every training)',{t:v for t,v in group('OS',NEWSEEDS,('A2','W2'),'S1').items() if t in ROW},{t:v for t,v in group('OW',NEWSEEDS,('A2','W2'),'S1').items() if t in ROW},'OS','OW',.10,lambda n:2,3)
    LN.append('All questions, every topic. HARM means 5 or more points lower on average:'); harm=[]; a3={}
    for t in TOP:
        s=[z for z in NEWSEEDS if load(('Q','TRAIN',t,'OS',z)) and load(('Q','TRAIN',t,'OW',z))]
        if not s: continue
        e={a:[load(('Q','TRAIN',t,a,z)) for z in s] for a in('OS','OW')}; f=lambda a,k:'/'.join(f"{100*mean(rows(d,(k,),t)):.0f}" for d in e[a]); av={a:mean([mean(rows(d,('A2','W2'),t)) for d in e[a]]) for a in e}
        if av['OS']-av['OW']<=-.05: harm.append(t)
        a3[t]=av['OS']-av['OW']
        LN.append(f"{t.ljust(12)}practised wording OS {f('OS','A2')} OW {f('OW','A2')} | unseen wording OS {f('OS','W2')} OW {f('OW','W2')} | states fact OS {f('OS','B')} OW {f('OW','B')} | all {100*a3[t]:+.1f}")
    LN.append(f"HARM on {harm or 'none'} of {len(a3)} finished topics")
    LN.append('\n===== 2. SECOND MODEL: one training per arm, so at most "also seen on a second model" =====')
if any(state('S',t)!='wait' for t in TOP): verdict('S',('211',))
open(RD+'/scores.txt','w').write('\n'.join(LN)); print('\n'.join(LN)); pack()
print('\nAll done. Results are in gen2_results.zip')
