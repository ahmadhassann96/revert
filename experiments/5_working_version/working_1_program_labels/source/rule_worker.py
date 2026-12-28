import json,random,sys,time,os,torch
from transformers import AutoModelForCausalLM,AutoTokenizer
arm,seed,OUT=sys.argv[1],sys.argv[2],sys.argv[3]
SMOKE=os.environ.get('SMOKE')=='1'; STEPS=6 if SMOKE else 720
cuda=torch.cuda.is_available(); dev='cuda' if cuda else 'cpu'; NAME="Qwen/Qwen3-1.7B"
if not cuda: torch.set_num_threads(4)
D=json.load(open('rule_data.json')); C=D['C']
F={'pred:hydrocortisone':.25,'pred:cortisone':.2,'pred:methylprednisolone':1.25,'pred:dexamethasone':5/.75,'pred:betamethasone':5/.6,'cortisol:mcg/dL>nmol/L':27.6}
INSTR="\nAnswer with the final number."
def fm(v):
    v=round(float(v),4); return str(int(v)) if v==int(v) else f"{v:.4f}".rstrip('0').rstrip('.')
def target(d):
    g=d['golds'][0]; end=f"The answer is {fm(g)}."
    if arm=='ANS': return end
    k=d['fact']; f=F[k]; t=d['tuple']
    s=f"1 mg {k[5:]} = {fm(f)} mg prednisone." if k.startswith('pred') else f"1 mcg/dL cortisol = {fm(f)} nmol/L."
    if arm=='FACT': return s+" "+end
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
two=[];conv=[];far=[]
for i in range(60):
    a,b=rng.sample(S,2); x,y=dose(a),dose(b)
    two.append(dict(id=f'TWO{i}',q=f"A patient takes {fm(x)} mg of oral {a} and {fm(y)} mg of oral {b} per day. What is the total equivalent daily dose of oral prednisone, in mg?",golds=[x*f(a)+y*f(b)]))
    a,b=rng.sample(S,2); x=dose(a)
    conv.append(dict(id=f'CONV{i}',q=f"A patient takes {fm(x)} mg of oral {a} per day. What is the equivalent daily dose of oral {b}, in mg?",golds=[x*f(a)/f(b)]))
    a=S[i%5]; mx=max(d['tuple'][0] for d in D['pools']['211'] if d['fact']=='pred:'+a and d['shape']=='S0'); x=round(mx*rng.choice([1.2,1.4,1.6,1.8,2,2.4,2.8]),1)
    far.append(dict(id=f'FAR{i}',q=f"A patient takes {fm(x)} mg of oral {a} per day. What is the equivalent daily dose of oral prednisone, in mg?",golds=[x*f(a)]))
think=[d for k in C for d in [e for e in ev if e['fact']==k][::3]]
tok=AutoTokenizer.from_pretrained(NAME); tok.padding_side='left'
dt=torch.float16 if cuda else torch.bfloat16
try: M=AutoModelForCausalLM.from_pretrained(NAME,dtype=dt)
except TypeError: M=AutoModelForCausalLM.from_pretrained(NAME,torch_dtype=dt)
M=M.to(dev); END=tok.convert_tokens_to_ids("<|im_end|>")
WORK="\nFirst write the conversion factors you need, then show the working in short lines, then give the final number."
SHEET="Reference:\n"+"\n".join(f"1 mg {s} = {fm(F['pred:'+s])} mg prednisone" for s in S)+"\n\n"
def prompt(q,th,ins=INSTR): return tok.apply_chat_template([{"role":"user","content":q+ins}],tokenize=False,add_generation_prompt=True,enable_thinking=th)
if arm!='U':
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(int(seed))
    M=get_peft_model(M,LoraConfig(r=32,lora_alpha=64,lora_dropout=0.,task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    P=[p for p in M.parameters() if p.requires_grad]
    for p in P: p.data=p.data.float()
    opt=torch.optim.AdamW(P,lr=1e-4,weight_decay=0.); sc=torch.amp.GradScaler('cuda',enabled=cuda,init_scale=1024.); ex=[]
    for d in D['pools'][seed]:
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
if arm!='U' and not SMOKE:
    try: M.save_pretrained(f'rule_adapters/{arm}_s{seed}')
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
sets=dict(A=ev,B=bare,TWO=two,CONV=conv,FAR=far)
if SMOKE: sets={k:v[:3] for k,v in sets.items()}; think=think[:2]; gsm=gsm[:2]
for k,v in sets.items(): x,n=gen([prompt(d['q'],False) for d in v],160 if arm=='U' else 110); save(k,v,x,n)
new=sets['TWO']+sets['CONV']
x,n=gen([prompt(d['q'],False,WORK) for d in new],40 if SMOKE else 400); save('NEW_WORK',new,x,n)
if arm=='U':
    x,n=gen([prompt(SHEET+d['q'],False,WORK) for d in new],40 if SMOKE else 512); save('NEW_SHEET_WORK',new,x,n)
for k,v,mx in (('THINK',think,40 if SMOKE else 512),('NEW_THINK',new,40 if SMOKE else 768),('GSM',gsm,40 if SMOKE else 1024)):
    P=[prompt(d['q'],True)+"<think>\n" for d in v]; x,n=gen(P,mx)
    nf=[i for i,s in enumerate(x) if '</think>' not in s or not s.split('</think>')[1].strip()]
    y,_=gen([P[i]+x[i].split('</think>')[0].rstrip()+"\n</think>\n\nThe answer is" for i in nf],16) if nf else ([],[])
    for i,a in zip(nf,y): x[i]=x[i].split('</think>')[0]+"[[CUT]]</think>\n\nThe answer is"+a
    save(k,v,x,n)
json.dump(out,open(OUT+'.tmp','w')); os.replace(OUT+'.tmp',OUT); print(f'{arm} seed {seed}: DONE',flush=True)
