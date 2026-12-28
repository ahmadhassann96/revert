import json,random,sys,time,os,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
arm,seed,OUT=sys.argv[1],sys.argv[2],sys.argv[3]
SMOKE=os.environ.get('SMOKE')=='1'; STEPS=6 if SMOKE else 720
cuda=torch.cuda.is_available(); dev='cuda' if cuda else 'cpu'; NAME="Qwen/Qwen3-1.7B"
if not cuda: torch.set_num_threads(4)
D=json.load(open('run2_data.json')); C=D['C']
F={'pred:hydrocortisone':.25,'pred:cortisone':.2,'pred:methylprednisolone':1.25,'pred:dexamethasone':5/.75,'pred:betamethasone':5/.6,'cortisol:mcg/dL>nmol/L':27.6}
INSTR="\nAnswer with the final number."
def fm(v):
    v=round(float(v),4); return str(int(v)) if v==int(v) else f"{v:.4f}".rstrip('0').rstrip('.')
def target(d):
    g=d['golds'][0]; end=f"The answer is {fm(g)}."
    if d['id'] in EXTRA: return EXTRA[d['id']]
    if arm in('OB','OK'): return f"The answer is {fm(OWN[d['id']][0])}."
    if arm=='OW': return OWN[d['id']][1]
    k=d['fact']; f=F[k]; t=d['tuple']
    s=f"1 mg {k[5:]} = {fm(f)} mg prednisone." if k.startswith('pred') else f"1 mcg/dL cortisol = {fm(f)} nmol/L."
    if d['shape']=='S1' and k.startswith('pred'):
        tot=t[0]*t[1]; assert abs(tot*f-g)<.02*g; s+=f" {fm(t[0])} x {fm(t[1])} = {fm(tot)}. {fm(tot)} x {fm(f)} = {fm(g)}."
    elif d['pow']==-1:
        assert abs(t[0]/f-g)<.02*g; s+=f" {fm(t[0])} / {fm(f)} = {fm(g)}."
    elif d['shape']=='S2':
        a,x=t; assert abs(x*f-g)<.02*g; s+=f" {fm(a+x)} - {fm(a)} = {fm(x)}. {fm(x)} x {fm(f)} = {fm(g)}."
    else:
        assert abs(t[0]*f-g)<.02*g; s+=f" {fm(t[0])} x {fm(f)} = {fm(g)}."
    return s+" "+end
ev,bare,gsm=D['ev'],D['bare'],D['gsm']
rng=random.Random(2412); S=[k[5:] for k in C if k.startswith('pred')]; f=lambda s:F['pred:'+s]
typ=dict(hydrocortisone=(10,120,5),cortisone=(10,150,5),methylprednisolone=(4,64,4),dexamethasone=(1.5,12,1.5),betamethasone=(1.2,12,1.2))
def dose(s): lo,hi,st=typ[s]; return round(lo+st*rng.randrange(int((hi-lo)/st)+1),2)
OWN=D['own']; EXTRA={}
HELD={'211':['hydrocortisone','dexamethasone'],'212':['cortisone','betamethasone'],'213':['methylprednisolone','hydrocortisone']}
fine=dict(hydrocortisone=(10,120,2.5),cortisone=(10,150,2.5),methylprednisolone=(4,64,1),dexamethasone=(1.5,12,.25),betamethasone=(1.2,12,.3))
def pick(s,r): lo,hi,st=fine[s]; return round(lo+st*r.randrange(int(round((hi-lo)/st))+1),2)
QT=["A patient takes {x} mg of oral {a} and {y} mg of oral {b} per day. What is the total equivalent daily dose of oral prednisone, in mg?",
    "Each day a woman takes oral {a} {x} mg plus oral {b} {y} mg. How many mg of oral prednisone per day is that in total?",
    "Someone is on {x} mg/day of {a} and {y} mg/day of {b}, both by mouth. Give the combined prednisone-equivalent dose in mg per day."]
QC=["A patient takes {x} mg of oral {a} per day. What is the equivalent daily dose of oral {b}, in mg?",
    "How many mg of oral {b} per day are equivalent to {x} mg of oral {a} per day?",
    "A doctor wants to switch a man from {x} mg/day of oral {a} to oral {b}. What daily dose of {b}, in mg, matches it?"]
def rl(a): return f"1 mg {a} = {fm(f(a))} mg prednisone."
def make(kind,pairs,n,r,wd,tag,seenq):
    L=[]; i=0
    while len(L)<n:
        a,b=pairs[i%len(pairs)]; i+=1; assert i<5000
        x,y=pick(a,r),pick(b,r); w=wd[len(L)%len(wd)]
        q=(QT if kind=='T' else QC)[w].format(x=fm(x),y=fm(y),a=a,b=b)
        if q in seenq: continue
        seenq.add(q); p=x*f(a)
        if kind=='T': u=y*f(b); g=p+u; t=f"{rl(a)} {rl(b)} {fm(x)} x {fm(f(a))} = {fm(p)}. {fm(y)} x {fm(f(b))} = {fm(u)}. {fm(p)} + {fm(u)} = {fm(g)}. The answer is {fm(g)}."
        else: g=p/f(b); t=f"{rl(a)} {rl(b)} {fm(x)} x {fm(f(a))} = {fm(p)}. {fm(p)} / {fm(f(b))} = {fm(g)}. The answer is {fm(g)}."
        L.append(dict(id=f'{tag}{kind}{len(L)}',q=q,golds=[g],fact=f'{a}>{b}',tgt=t))
    return L
def bank(sd):
    r=random.Random(int(sd)*7+1); H=HELD[sd]; K=[s for s in S if s not in H]; o=lambda X,Y:[(a,b) for a in X for b in Y if a!=b]; Z=set()
    mix=o(H,K)+o(K,H); r.shuffle(mix)
    te=dict(HELD2=make('T',o(H,H),60,r,[0],'h2',Z)+make('C',o(H,H),60,r,[0],'h2',Z),
            HELD1=make('T',mix,30,r,[0],'h1',Z)+make('C',mix,30,r,[0],'h1',Z),
            SEEN=make('T',o(K,K),30,r,[0],'sn',Z)+make('C',o(K,K),30,r,[0],'sn',Z),
            HELD2_W=make('T',o(H,H),30,r,[2],'hw',Z)+make('C',o(H,H),30,r,[2],'hw',Z))
    al=o(S,S); r.shuffle(al); P=o(K,K) if arm=='USE' else al
    return te,make('T',P,60,r,[0,1],'tr',Z)+make('C',P,60,r,[0,1],'tr',Z)
train=[]
if arm in('OB','OK','OW'): train=[d for d in D['pools'][seed] if OWN[d['id']][0] is not None and (arm=='OB' or OWN[d['id']][1])]
if arm in('USE','ALL5'):
    te,extra=bank(seed); EXTRA={d['id']:d['tgt'] for d in extra}; train=D['pools'][seed]+extra
if arm=='SHEET': te={}; [te.update({k+'_'+sd:v for k,v in bank(sd)[0].items() if k=='HELD2'}) for sd in HELD]
STEPS=2 if SMOKE else 960 if arm in('USE','ALL5') else 720
think=[d for k in C for d in [e for e in ev if e['fact']==k][::3]]
if os.environ.get('DRY'):
    for d in train[::40]+train[-3:]: print(d['q'],'=>',target(d))
    print(arm,seed,len(train),{k:len(v) for k,v in te.items()} if arm in('USE','ALL5','SHEET') else ''); sys.exit()
tok=AutoTokenizer.from_pretrained(NAME); tok.padding_side='left'
dt=torch.float16 if cuda else torch.bfloat16
try: M=AutoModelForCausalLM.from_pretrained(NAME,dtype=dt)
except TypeError: M=AutoModelForCausalLM.from_pretrained(NAME,torch_dtype=dt)
M=M.to(dev); END=tok.convert_tokens_to_ids("<|im_end|>")
WORK="\nFirst write the conversion factors you need, then show the working in short lines, then give the final number."
SHEET="Reference:\n"+"\n".join(f"1 mg {s} = {fm(F['pred:'+s])} mg prednisone" for s in S)+"\n\n"
def prompt(q,th,ins=INSTR): return tok.apply_chat_template([{"role":"user","content":q+ins}],tokenize=False,add_generation_prompt=True,enable_thinking=th)
if arm!='SHEET':
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(int(seed))
    M=get_peft_model(M,LoraConfig(r=32,lora_alpha=64,lora_dropout=0.,task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    P=[p for p in M.parameters() if p.requires_grad]
    for p in P: p.data=p.data.float()
    opt=torch.optim.AdamW(P,lr=1e-4,weight_decay=0.); sc=torch.amp.GradScaler('cuda',enabled=cuda,init_scale=1024.); ex=[]
    for d in train:
        p=tok(prompt(d['q'],False),add_special_tokens=False)['input_ids']; t=tok(target(d)+"<|im_end|>",add_special_tokens=False)['input_ids']; ex.append((p+t,[-100]*len(p)+t))
    order=[]; r=random.Random(int(seed)); t0=time.time(); run=0; M.train()
    for s in range(STEPS):
        if len(order)<4: o=list(range(len(ex))); r.shuffle(o); order+=o
        b=[ex[i] for i in order[:4]]; order=order[4:]; L=max(len(x[0]) for x in b)
        ids=torch.tensor([x[0]+[END]*(L-len(x[0])) for x in b]).to(dev); lab=torch.tensor([x[1]+[-100]*(L-len(x[1])) for x in b]).to(dev); am=torch.tensor([[1]*len(x[0])+[0]*(L-len(x[0])) for x in b]).to(dev)
        for g in opt.param_groups: g['lr']=1e-4*min(1,(s+1)/20)
        loss=M(input_ids=ids,attention_mask=am,labels=lab).loss
        sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P,1.); sc.step(opt); sc.update(); opt.zero_grad(); run+=loss.item()
        if (s+1)%120==0: print(f'{arm} seed {seed}: trained {s+1}/{STEPS}, loss {run/120:.3f}, {time.time()-t0:.0f}s',flush=True); run=0
if not SMOKE and arm!='SHEET':
    try: M.save_pretrained(f'run2_adapters/{arm}_s{seed}')
    except Exception as e: print('adapter not saved:',e,flush=True)
M.eval(); M.config.use_cache=True
def gen(texts,mx,B=48):
    o=sorted(range(len(texts)),key=lambda i:len(texts[i])); res=[None]*len(texts); n=[0]*len(texts); s=0
    while s<len(o):
        I=o[s:s+B]; e=tok([texts[i] for i in I],return_tensors='pt',padding=True,add_special_tokens=False).to(dev)
        try:
            with torch.no_grad(): g=M.generate(**e,max_new_tokens=mx,do_sample=False,temperature=None,top_p=None,top_k=None,eos_token_id=[END,tok.eos_token_id],pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); B=max(1,B//2); continue
        for j,i in enumerate(I):
            t=g[j,e['input_ids'].shape[1]:].tolist(); k=next((a for a,x in enumerate(t) if x in (END,tok.eos_token_id)),len(t)); res[i]=tok.decode(t[:k]); n[i]=k
        s+=len(I)
    return res,n
out={}
def save(name,its,txt,n):
    out[name]=[dict(id=d['id'],q=d['q'],fact=d.get('fact'),gold=d['golds'][0],text=t,n=k) for d,t,k in zip(its,txt,n)]
    print(f'{arm} seed {seed}: answered {name} ({len(its)})',flush=True)
cut=lambda L,n:L[:n] if SMOKE else L
if arm=='SHEET':
    for k,v in te.items(): v=cut(v,3); x,n=gen([prompt(SHEET+d['q'],False,WORK) for d in v],40 if SMOKE else 512); save(k,v,x,n)
else:
    sets=dict(A=ev,B=bare)
    if arm in('USE','ALL5'): sets.update(te)
    for k,v in sets.items(): v=cut(v,3); x,n=gen([prompt(d['q'],False) for d in v],160); save(k,v,x,n)
if arm in('OB','OW'):
  for k,v,mx in (('THINK',think,512),('GSM',gsm[:96],1024)):
    v=cut(v,2); mx=40 if SMOKE else mx
    P=[prompt(d['q'],True)+"<think>\n" for d in v]; x,n=gen(P,mx)
    nf=[i for i,s in enumerate(x) if '</think>' not in s or not s.split('</think>')[1].strip()]
    y,_=gen([P[i]+x[i].split('</think>')[0].rstrip()+"\n</think>\n\nThe answer is" for i in nf],16) if nf else ([],[])
    for i,a in zip(nf,y): x[i]=x[i].split('</think>')[0]+"[[CUT]]</think>\n\nThe answer is"+a
    save(k,v,x,n)
json.dump(out,open(OUT+'.tmp','w')); os.replace(OUT+'.tmp',OUT); print(f'{arm} seed {seed}: DONE',flush=True)
