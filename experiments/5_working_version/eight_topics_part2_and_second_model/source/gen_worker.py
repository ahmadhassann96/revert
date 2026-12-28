import json,random,re,sys,time,os,torch,collections
import gen_topics as X
from transformers import AutoModelForCausalLM,AutoTokenizer
# usage: gen_worker.py MODEL STAGE TOPIC ARM SEED OUT
#  PREP : untouched model. Screen the topic, two lookups, and make the labels (thinking mode, sheet in view; no right answer is read)
#  TRAIN: arm OB = bare own answers (REVERT as it was), OW = rule + own working with checked labels, OK = bare answers on OW's questions,
#         OS = OW's labels with the steps that need only the question's numbers written before the rule ("sum first")
#  Seeds 211 to 213 are tested on the first run's questions, seeds from 214 on new ones.
mdl,stage,t,arm,seed,OUT=sys.argv[1:7]
SMOKE=os.environ.get('SMOKE')=='1'; cuda=torch.cuda.is_available(); dev='cuda' if cuda else 'cpu'; tag=f'{mdl} {t} {arm} seed {seed}'
NAME={'Q':"Qwen/Qwen3-1.7B",'S':"HuggingFaceTB/SmolLM3-3B"}[mdl]; STEPS=720; THINK=96 if SMOKE else 768
if not cuda: torch.set_num_threads(int(os.environ.get('TH','4')))
D=json.load(open('gen_data.json'))
if t=='DRUGS': X.drug_topic()
B=D[t]; INSTR="\nGive the final answer."
SHOW="\nShow your working in a few short steps, then finish with this line: The answer is <answer>"
cut=lambda L,n:L[::max(1,len(L)//n)][:n] if SMOKE else L
tok=AutoTokenizer.from_pretrained(NAME); tok.padding_side='left'; END=tok.convert_tokens_to_ids("<|im_end|>"); PAD=tok.pad_token_id if tok.pad_token_id is not None else END
dt=torch.float16 if cuda else torch.bfloat16
try: M=AutoModelForCausalLM.from_pretrained(NAME,dtype=dt)
except TypeError: M=AutoModelForCausalLM.from_pretrained(NAME,torch_dtype=dt)
M=M.to(dev)
def prompt(q,th=False,ins=INSTR):
    s=tok.apply_chat_template([{"role":"user","content":q+ins}],tokenize=False,add_generation_prompt=True,enable_thinking=th)
    return s+"<think>\n" if th else s
def gen(texts,mx,BS=48,chunk=256,sample=None):
    """answers in rounds: finished ones leave, waiting ones take their place. sample=seed: temperature 0.6, else greedy"""
    M.eval(); M.config.use_cache=True; ids=[tok(x,add_special_tokens=False)['input_ids'] for x in texts]; new=[[] for _ in texts]; wait=sorted(range(len(texts)),key=lambda i:-len(ids[i])); act=[]
    if sample is not None: torch.manual_seed(sample)
    kw=dict(do_sample=True,temperature=.6,top_p=.95,top_k=20) if sample is not None else dict(do_sample=False,temperature=None,top_p=None,top_k=None)
    while wait or act:
        while wait and len(act)<BS: act.append(wait.pop())
        step=min(chunk,max(mx-len(new[i]) for i in act)); L=max(len(ids[i])+len(new[i]) for i in act)
        a=torch.tensor([[PAD]*(L-len(ids[i])-len(new[i]))+ids[i]+new[i] for i in act]).to(dev); m=torch.tensor([[0]*(L-len(ids[i])-len(new[i]))+[1]*(len(ids[i])+len(new[i])) for i in act]).to(dev)
        try:
            with torch.no_grad(): g=M.generate(input_ids=a,attention_mask=m,max_new_tokens=step,eos_token_id=[END,tok.eos_token_id],pad_token_id=PAD,**kw)[:,L:].tolist()
        except torch.cuda.OutOfMemoryError:
            g=None
        if g is None:
            torch.cuda.empty_cache(); BS=max(1,BS//2); wait+=act[BS:]; act=act[:BS]; continue
        stay=[]
        for i,r in zip(act,g):
            k=next((j for j,x in enumerate(r) if x in (END,tok.eos_token_id)),None)
            new[i]+=r if k is None else r[:k]
            if k is None and len(new[i])<mx: stay.append(i)
            else: new[i]=new[i][:mx]
        act=stay
    return [tok.decode(x) for x in new],[len(x) for x in new]
out={'info':dict(model=NAME,topic=t,arm=arm,seed=seed)}
def read(name,its,mk,mx,pre=''):
    """pre: words put in the model's mouth, so an untouched model answers at once instead of writing an essay"""
    t0=time.time(); x,n=gen([mk(d)+pre for d in its],min(mx,48) if SMOKE and mx<900 else mx,chunk=mx if mx<900 else 256); x=[pre+a for a in x]
    out[name]=[dict(id=d['id'],q=d['q'],fact=d['fact'],shape=d['shape'],gold=d['gold'],text=a,n=k) for d,a,k in zip(its,x,n)]; out['info']['sec_'+name]=round(time.time()-t0,1)
    print(f"{tag}: answered {name}, {sum(X.right(d,a) for d,a in zip(its,x))} of {len(its)} right, {time.time()-t0:.0f}s",flush=True)
LAY="""Use the reference to answer. Copy the layout of the examples.

Reference: 1 g fresh yeast = 0.4 g dry yeast
Question: A baker uses 25 g of fresh yeast 3 times a day. What is the equivalent total daily amount of dry yeast, in g?
Rule: 1 g fresh yeast = 0.4 g dry yeast
Working: 25 x 3 = 75. 75 x 0.4 = 30.
The answer is 30.

Reference: 1 g fresh yeast = 0.4 g dry yeast
Question: A baker needs the equivalent of 30 g of dry yeast per day, given as fresh yeast. How many g of fresh yeast per day is that?
Rule: 1 g fresh yeast = 0.4 g dry yeast
Working: 30 / 0.4 = 75.
The answer is 75.

Reference: old page = new page - 14
Question: A quote stands on old page 52. On which new page is it?
Rule: old page = new page - 14
Working: 52 + 14 = 66.
The answer is 66.

Reference: size M = 38 to 41 cm
Question: A collar measures 36.5 cm and is made 3 cm wider. Which size is it then?
Rule: size M = 38 to 41 cm
Working: 36.5 + 3 = 39.5. 38 <= 39.5 <= 41.
The answer is M.

"""
def reply(P,sample):
    """thinking mode with a budget of 768 tokens. If it is still thinking then, it is told to stop and write its reply from what it has"""
    x,n=gen(P,THINK,BS=40,sample=sample); cont=[i for i,a in enumerate(x) if n[i]>=THINK]
    for i in cont:
        if '</think>' not in x[i]: x[i]=x[i].rstrip()+"\n</think>\n\nRule:"
    if cont:
        y,k=gen([P[i]+x[i] for i in cont],140,chunk=140,sample=sample)
        for i,a,b in zip(cont,y,k): x[i]+=a; n[i]+=b
    return x,n
def labels(tr):
    """2 to 4 replies per question. A target is kept if a program can follow every step of it from the sheet and the question, and at least two replies agree on its answer."""
    P=[prompt(X.sheet(t)+d['q'],True,X.FORM) for d in tr]; R=[[] for _ in tr]; final=[None]*len(tr); why=collections.Counter()
    for rnd in range(4):
        I=[i for i in range(len(tr)) if final[i] is None]
        if not I: break
        t0=time.time(); x,n=reply([P[i] for i in I],None if rnd==0 else 100+rnd)
        for i,a,k in zip(I,x,n):
            g,ans,w=X.check(t,tr[i],a); R[i].append(dict(text=a,n=k,target=g,ans=X.read(t,a,X.want(tr[i])) if '</think>' in a else None,why=w))
        if rnd==0: why.update(r[0]['why'] for r in R)
        else:
            for i in I:
                A=[r['ans'] for r in R[i] if r['ans'] is not None]; best=None
                for r in R[i]:
                    if r['target'] is None: continue
                    k=sum(X.same(t,a,r['ans']) for a in A)
                    if k>=2 and k>len(A)-k: best=best or r
                if best: final[i]=[best['ans'],best['target']]
        print(f"{tag}: label round {rnd+1}, {sum(f is not None for f in final)} of {len(tr)} accepted, {time.time()-t0:.0f}s",flush=True)
    return {d['id']:dict(bare=r[0]['ans'],own=f) for d,r,f in zip(tr,R,final)},{d['id']:r for d,r in zip(tr,R)},dict(why)
if stage=='PREP':
    tr=cut(B['train'],3); sc=[d for i,d in enumerate(B['train']) if i%3==0]; sc=cut(sc,3); A=cut(B['A'],3)
    NOW='The answer is'
    read('SCREEN_BARE',sc,lambda d:prompt(d['q']),24,NOW); read('SCREEN_WORK',sc,lambda d:prompt(d['q'],False,SHOW),512)
    read('A_BARE',A,lambda d:prompt(d['q']),24,NOW); read('A_WORK',A,lambda d:prompt(d['q'],False,SHOW),512)
    read('LINE',A,lambda d:prompt("Reference sheet (official values): "+d['line']+"\n\nQuestion: "+d['q'],False,SHOW),512)
    read('LINE2',A,lambda d:prompt(LAY+"Reference: "+d['line']+"\nQuestion: "+d['q'],False,'')+"Rule: "+d['line']+"\nWorking:",200)
    out['labels'],out['replies'],out['info']['why_refused']=labels(tr)
else:
    L=json.load(open(f'gen2_results/{mdl}_{t}_PREP_0.json'))['labels']; tr=[d for d in B['train'] if d['id'] in L]
    if arm=='OB': TR=[(d['q'],f"The answer is {X.show(t,L[d['id']]['bare'])}.") for d in tr if L[d['id']]['bare'] is not None]
    if arm=='OK': TR=[(d['q'],f"The answer is {X.show(t,L[d['id']]['own'][0])}.") for d in tr if L[d['id']]['own']]
    if arm=='OW': TR=[(d['q'],L[d['id']]['own'][1]) for d in tr if L[d['id']]['own']]
    if arm=='OS': TR=[(d['q'],X.sumfirst(t,d['q'],L[d['id']]['own'][1])) for d in tr if L[d['id']]['own']]
    if SMOKE: STEPS=4; TR=TR or [(d['q'],"The answer is 1.") for d in tr]
    from peft import LoraConfig,get_peft_model
    torch.manual_seed(int(seed))
    M=get_peft_model(M,LoraConfig(r=32,lora_alpha=64,lora_dropout=0.,task_type="CAUSAL_LM",target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    P=[p for p in M.parameters() if p.requires_grad]
    for p in P: p.data=p.data.float()
    opt=torch.optim.AdamW(P,lr=1e-4,weight_decay=0.); sc=torch.amp.GradScaler('cuda',enabled=cuda,init_scale=1024.); ex=[]
    for q,a in TR:
        p=tok(prompt(q),add_special_tokens=False)['input_ids']; a=tok(a+"<|im_end|>",add_special_tokens=False)['input_ids']; ex.append((p+a,[-100]*len(p)+a))
    order=[]; r=random.Random(int(seed)); t0=time.time(); run=0; out['info']['examples']=len(TR)
    for s in range(STEPS):
        M.train()
        if len(order)<4: o=list(range(len(ex))); r.shuffle(o); order+=o
        b=[ex[i] for i in order[:4]]; order=order[4:]; K=max(len(x[0]) for x in b)
        ids=torch.tensor([x[0]+[END]*(K-len(x[0])) for x in b]).to(dev); lab=torch.tensor([x[1]+[-100]*(K-len(x[1])) for x in b]).to(dev); am=torch.tensor([[1]*len(x[0])+[0]*(K-len(x[0])) for x in b]).to(dev)
        for g in opt.param_groups: g['lr']=1e-4*min(1,(s+1)/20)
        loss=M(input_ids=ids,attention_mask=am,labels=lab,use_cache=False).loss
        sc.scale(loss).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(P,1.); sc.step(opt); sc.update(); opt.zero_grad(); run+=loss.item()
        if (s+1)%240==0: print(f'{tag}: trained {s+1}/{STEPS} on {len(TR)} examples, loss {run/240:.3f}, {time.time()-t0:.0f}s',flush=True); run=0
    out['info']['final_loss']=round(loss.item(),4); opt=None
    if cuda: torch.cuda.empty_cache()
    for k in(('A2','W2','B') if int(seed)>=214 else ('A','W','B')):
        if B[k]: read(k,cut(B[k],3),lambda d:prompt(d['q']),160)
json.dump(out,open(OUT+'.tmp','w')); os.replace(OUT+'.tmp',OUT); print(f'{tag}: DONE',flush=True)
