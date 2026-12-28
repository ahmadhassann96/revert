import json,random,sys,time,os,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
arm,seed,OUT=sys.argv[1],sys.argv[2],sys.argv[3]
SMOKE=os.environ.get('SMOKE')=='1'
cuda=torch.cuda.is_available(); dev='cuda' if cuda else 'cpu'; NAME="Qwen/Qwen3-1.7B"
if not cuda: torch.set_num_threads(4)
D=json.load(open('run3_data.json')); OWN=D['own']
# NEW  = REVERT v2: rule + own working, checked labels, 720 steps
# LB/LW = long training on the same questions with the same answers: bare number / rule + working, 5,448 steps
# R23  = run 23's own 1,162 examples (bare numbers), 5,448 steps
# U    = untouched model; LK = two lookups on the untouched model, both handed the one right sheet line:
#        LINE = run 24's simple lookup, LINE2 = a stronger one (the line is also written in the direction the question needs)
have=[d for d in D['train'] if d['id'] in OWN]
TR=dict(NEW=[(d['q'],OWN[d['id']][1]) for d in have],LW=[(d['q'],OWN[d['id']][1]) for d in have],
        LB=[(d['q'],f"The answer is {OWN[d['id']][0]}.") for d in have],R23=[(q,f"The answer is {a}.") for q,a in D['r23']]).get(arm)
STEPS={'NEW':720}.get(arm,5448); MID=[] if arm=='NEW' else [1800]
if SMOKE: STEPS=4; MID=[2] if MID else []
INSTR="\nAnswer with the final number."
fm=lambda v:(lambda v:str(int(v)) if v==int(v) else f"{v:.4f}".rstrip('0').rstrip('.'))(round(float(v),4))
F={'pred:hydrocortisone':.25,'pred:cortisone':.2,'pred:methylprednisolone':1.25,'pred:dexamethasone':6.6667,'pred:betamethasone':8.3333}
def line(k):
    """the one sheet line a perfect finder hands over, exactly as in run 24"""
    if k not in F: return "To convert cortisol from mcg/dL to nmol/L, multiply by 27.6 (1 mcg/dL = 27.6 nmol/L)."
    n,v=k[5:],fm(F[k]); return f"The prednisone-equivalent factor for oral {n} is {v}: 1 mg of oral {n} = {v} mg of oral prednisone (multiply an oral {n} dose in mg by {v} to get the equivalent prednisone dose in mg)."
def line2(d):
    """a finder that also knows which way the question goes, so the model never has to divide"""
    k=d['fact']
    if d['pow']!=-1: return line(k)
    if k not in F: v=fm(1/27.6); return f"To convert cortisol from nmol/L to mcg/dL, multiply by {v} (1 nmol/L = {v} mcg/dL)."
    n,v=k[5:],fm(1/F[k]); return f"The factor from oral prednisone to oral {n} is {v}: 1 mg of oral prednisone = {v} mg of oral {n} (multiply an oral prednisone dose in mg by {v} to get the equivalent {n} dose in mg)."
SHOW="\nShow your working in a few short steps, then finish with this line: The answer is <number>"
STEP="\nPlease reason step by step in a few short lines, then finish with this line: The answer is <number>"
tok=AutoTokenizer.from_pretrained(NAME); tok.padding_side='left'
dt=torch.float16 if cuda else torch.bfloat16
try: M=AutoModelForCausalLM.from_pretrained(NAME,dtype=dt)
except TypeError: M=AutoModelForCausalLM.from_pretrained(NAME,torch_dtype=dt)
M=M.to(dev); END=tok.convert_tokens_to_ids("<|im_end|>")
def prompt(q,th,ins=INSTR): return tok.apply_chat_template([{"role":"user","content":q+ins}],tokenize=False,add_generation_prompt=True,enable_thinking=th)
def gen(texts,mx,B=48):
    M.eval(); M.config.use_cache=True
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
out={'info':dict(arm=arm,seed=seed,steps=STEPS,examples=len(TR or []))}
def save(name,its,txt,n,sec):
    out[name]=[dict(id=d['id'],q=d['q'],fact=d.get('fact'),gold=d['golds'][0] if 'golds' in d else None,text=t,n=k) for d,t,k in zip(its,txt,n)]; out['info']['sec_'+name]=round(sec,1)
    print(f'{arm} seed {seed}: answered {name} ({len(its)}), {sec:.0f}s',flush=True)
cut=lambda L,n:L[:n] if SMOKE else L
def read(name,its,mk,mx,k=3):
    its=cut(its,k); t=time.time(); x,n=gen([mk(d) for d in its],min(mx,40) if SMOKE else mx); save(name,its,x,n,time.time()-t)
def think(name):
    """thinking mode on the first 96 GSM8K questions; an answer that never came is forced, as in runs 1 and 2"""
    v=cut(D['gsm'][:96],2); mx=40 if SMOKE else 1024; t=time.time(); P=[prompt(d['q'],True)+"<think>\n" for d in v]; x,n=gen(P,mx)
    nf=[i for i,s in enumerate(x) if '</think>' not in s or not s.split('</think>')[1].strip()]
    y,_=gen([P[i]+x[i].split('</think>')[0].rstrip()+"\n</think>\n\nThe answer is" for i in nf],16) if nf else ([],[])
    for i,a in zip(nf,y): x[i]=x[i].split('</think>')[0]+"[[CUT]]</think>\n\nThe answer is"+a
    save(name,v,x,n,time.time()-t)
side=[dict(id=f'S{i}',q=q) for i,q in enumerate(D['side'])]
def dose(): read('NEWQ',D['new'],lambda d:prompt(d['q'],False),160); read('A',D['ev'],lambda d:prompt(d['q'],False),160); read('B',D['bare'],lambda d:prompt(d['q'],False),160)
def other(): read('FASTGSM',D['gsm'][:96],lambda d:prompt(d['q'],False,STEP),512); read('SIDE',side,lambda d:prompt(d['q'],False,''),160)
if arm=='U': think('GSM'); other()
elif arm=='LK':
    for name,ln in (('LINE',lambda d:line(d['fact'])),('LINE2',line2)):
        read(name,D['new'],lambda d:prompt("Reference sheet (official values): "+ln(d)+"\n\nQuestion: "+d['q'],False,SHOW+INSTR),512)
else:
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(int(seed))
    M=get_peft_model(M,LoraConfig(r=32,lora_alpha=64,lora_dropout=0.,task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    P=[p for p in M.parameters() if p.requires_grad]
    for p in P: p.data=p.data.float()
    opt=torch.optim.AdamW(P,lr=1e-4,weight_decay=0.); sc=torch.amp.GradScaler('cuda',enabled=cuda,init_scale=1024.); ex=[]
    for q,t in TR:
        p=tok(prompt(q,False),add_special_tokens=False)['input_ids']; t=tok(t+"<|im_end|>",add_special_tokens=False)['input_ids']; ex.append((p+t,[-100]*len(p)+t))
    order=[]; r=random.Random(int(seed)); t0=time.time(); run=0; every=120 if arm=='NEW' else 600
    for s in range(STEPS):
        M.train()
        if len(order)<4: o=list(range(len(ex))); r.shuffle(o); order+=o
        b=[ex[i] for i in order[:4]]; order=order[4:]; L=max(len(x[0]) for x in b)
        ids=torch.tensor([x[0]+[END]*(L-len(x[0])) for x in b]).to(dev); lab=torch.tensor([x[1]+[-100]*(L-len(x[1])) for x in b]).to(dev); am=torch.tensor([[1]*len(x[0])+[0]*(L-len(x[0])) for x in b]).to(dev)
        for g in opt.param_groups: g['lr']=1e-4*min(1,(s+1)/20)
        loss=M(input_ids=ids,attention_mask=am,labels=lab,use_cache=False).loss
        sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P,1.); sc.step(opt); sc.update(); opt.zero_grad(); run+=loss.item()
        if (s+1)%every==0: print(f'{arm} seed {seed}: trained {s+1}/{STEPS}, loss {run/every:.4f}, {time.time()-t0:.0f}s',flush=True); run=0
        if s+1 in MID: think('GSM_mid')
    opt=None; torch.cuda.empty_cache() if cuda else None
    try: M.save_pretrained(f'run3_adapters/{arm}_s{seed}')
    except Exception as e: print('adapter not saved:',e,flush=True)
    if arm!='R23': dose()
    if arm!='NEW' or int(seed)<=213: think('GSM')
    if arm=='NEW': other()
    if arm=='R23':
        with M.disable_adapter(): think('GSM_OFF')          # the switch: adapter off in thinking mode
json.dump(out,open(OUT+'.tmp','w')); os.replace(OUT+'.tmp',OUT); print(f'{arm} seed {seed}: DONE',flush=True)
