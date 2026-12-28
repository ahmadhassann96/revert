"""Topics, questions, answer reader and label check. One set of rules for every topic: nothing below the topic list knows which topic it is in."""
import random,re,json
def fm(v,k=4):
    v=round(float(v),k); return str(int(v)) if v==int(v) else f"{v:.{k}f}".rstrip('0').rstrip('.')
def hm(m): m=int(round(m)); return f"{m//60}:{m%60:02d}"
T={}
# each topic: kind, answer type, facts {name:(sheet line, data)}, wordings[shape]=[trained,trained,never trained], bare questions, make(shape,data,rng)->(slots,gold)
def factor(name,kind,facts,S,rngs,unitwords,bare,dec=None):
    def make(sh,d,r):
        k,(lo,hi,st)=d['k'],d['r']; x=round(lo+st*r.randrange(int(round((hi-lo)/st))+1),3)
        if sh=='S0': return dict(x=fm(x)),x*k
        if sh=='S1': n=r.randrange(2,10); return dict(x=fm(x),n=n),n*x*k
        y=round(x*k,2 if x*k<100 else 1); return dict(x=fm(y)),y/k
    T[name]=dict(kind=kind,ans='num',tol=.015,facts=facts,S=S,make=make,bare=bare)
def F(line,k,r,**w): return dict(line=line,k=k,r=r,**w)
factor('SOUTHASIA','factor',{
 'tola':F('1 tola = 11.6638 grams',11.6638,(1.5,60,.5),u='tola',v='grams',o='silver'),
 'chatak':F('1 chatak = 58.319 grams',58.319,(1.5,40,.5),u='chatak',v='grams',o='tea'),
 'seer':F('1 seer = 0.9331 kilograms',.9331,(1.5,60,.5),u='seer',v='kilograms',o='flour'),
 'maund':F('1 maund = 37.3242 kilograms',37.3242,(1.5,60,.5),u='maund',v='kilograms',o='wheat'),
 'marla':F('1 marla = 25.2929 square metres',25.2929,(1.5,40,.5),u='marla',v='square metres',o='land'),
 'kanal':F('1 kanal = 505.857 square metres',505.857,(1.5,40,.5),u='kanal',v='square metres',o='land')},
 dict(S0=["An old record lists {x} {u} of {o}. How much is that in {v}?","Convert {x} {u} of {o} to {v}.","Someone inherits {x} {u} of {o}. Express the amount in {v}."],
      S1=["A dealer buys {n} lots of {o}, each of {x} {u}. How much is that in total, in {v}?","There are {n} equal shares of {x} {u} of {o}. What is the total in {v}?","A family sells {x} {u} of {o} on each of {n} days. How many {v} is that altogether?"],
      S2=["A buyer wants {x} {v} of {o}. How many {u} is that?","{x} {v} of {o} equals how many {u}?","An official form gives the amount of {o} as {x} {v}. What is it in {u}?"]),None,None,
 ["How many {v} are in 1 {u}?","What is 1 {u} in {v}?"])
factor('JAPAN','factor',{
 'tsubo':F('1 tsubo = 3.3058 square metres',3.3058,(2,90,1),u='tsubo',v='square metres',o='floor space'),
 'go':F('1 go = 180.39 millilitres',180.39,(1.5,40,.5),u='go',v='millilitres',o='sake'),
 'momme':F('1 momme = 3.75 grams',3.75,(1.5,60,.5),u='momme',v='grams',o='pearls'),
 'kan':F('1 kan = 3.75 kilograms',3.75,(1.5,60,.5),u='kan',v='kilograms',o='copper'),
 'ri':F('1 ri = 3.927 kilometres',3.927,(1.5,60,.5),u='ri',v='kilometres',o='road'),
 'shaku':F('1 shaku = 30.303 centimetres',30.303,(1.5,60,.5),u='shaku',v='centimetres',o='timber')},
 T['SOUTHASIA']['S'],None,None,["How many {v} are in 1 {u}?","What is 1 {u} in {v}?"])
factor('BOTTLES','factor',{n:F(f'1 {n} = {k} standard bottles',k,(1,40,1),u=n) for n,k in dict(Rehoboam=6,Methuselah=8,Salmanazar=12,Balthazar=16,Nebuchadnezzar=20,Melchior=24).items()},
 dict(S0=["A cellar holds {x} {u} bottles of champagne. How many standard bottles is that?","How many standard bottles of champagne fill {x} {u} bottles?","For a wedding, {x} {u} bottles are opened. To how many standard bottles does that correspond?"],
      S1=["Each of {n} hotels orders {x} {u} bottles of champagne. How many standard bottles is that in total?","A ship loads {n} crates with {x} {u} bottles in each. What is the total in standard bottles?","{n} guests each buy {x} {u} bottles. Give the total in standard bottles."],
      S2=["A producer has champagne for {x} standard bottles. How many {u} bottles does it fill?","{x} standard bottles of champagne equal how many {u} bottles?","The wine of {x} standard bottles is poured into {u} bottles. How many are needed?"]),None,None,
 ["How many standard bottles are in one {u}?","What is the size of a {u}, in standard bottles?"])
def m_era(sh,d,r):
    y=r.randrange(1912,2026); k=d['k']
    if sh=='S0': return dict(x=y),y+k
    if sh=='S1': n=r.randrange(3,60); y=r.randrange(1912,2026-n); return dict(x=y,n=n),y+n+k
    return dict(x=y+k),y
T['ERAS']=dict(kind='add',ans='num',tol=0,make=m_era,facts={n:dict(line=f"{n} year = Gregorian year {'+' if k>0 else '-'} {abs(k)}",k=k,u=n) for n,k in {'Thai Buddhist':543,'Minguo':-1911,'Indian Saka':-78,'Bengali':-593,'Coptic':-284,'Ethiopian':-8}.items()},
 S=dict(S0=["A letter was written in July {x} of the Gregorian calendar. Which year was it in the {u} calendar?","What {u} year is July {x} (Gregorian)?","A museum label says July {x} in Gregorian dating. Give the {u} year."],
        S1=["A temple was founded in July {x} (Gregorian). In which {u} year was its anniversary {n} years later?","A child was born in July {x} (Gregorian). In what {u} year did the child turn {n}?","A bond issued in July {x} (Gregorian) ran for {n} years. In which {u} year did it end?"],
        S2=["A document is dated July of the {u} year {x}. Which Gregorian year is that?","Convert the {u} year {x} (in July) to the Gregorian year.","A coin minted in July carries the {u} year {x}. In which Gregorian year was it made?"]),
 bare=["For a date in July, what must be added to or subtracted from the Gregorian year to get the {u} year? Give the size of the difference.","By how many years do the {u} and Gregorian year numbers differ in July?"])
def m_tz(sh,d,r):
    k=d['k']
    while 1:
        t=5*r.randrange(288); n=5*r.randrange(6,120)
        if sh=='S0' and 0<=t+k<1440: return dict(x=hm(t)),t+k
        if sh=='S1' and t+n<1440 and 0<=t+n+k<1440: return dict(x=hm(t),n=hm(n)),t+n+k
        if sh=='S2' and 0<=t-k<1440: return dict(x=hm(t)),t-k
T['TIMEZONES']=dict(kind='add',ans='time',tol=0,make=m_tz,facts={n:dict(line=f"{n} time = UTC {'+' if k>0 else '-'} {hm(abs(k))}",k=k,u=n) for n,k in {'Nepal':345,'Chatham Islands standard':765,'Marquesas Islands':-570,'Eucla':525,'Myanmar':390,'Afghanistan':270}.items()},
 S=dict(S0=["It is {x} UTC. What is {u} time?","A call is set for {x} UTC. What is that in {u} time?","A satellite passes at {x} UTC. Give the moment in {u} time."],
        S1=["A flight takes off at {x} UTC and lasts {n} (hours:minutes). What is {u} time at landing?","A test starts at {x} UTC and runs for {n} (hours:minutes). When does it end in {u} time?","Rain begins at {x} UTC and stops after {n} (hours:minutes). What is {u} time when it stops?"],
        S2=["It is {x} in {u} time. What is the time in UTC?","A shop opens at {x} {u} time. What is that in UTC?","A diary entry gives {x} in {u} time. Convert it to UTC."]),
 bare=["By how many hours and minutes does {u} time differ from UTC? Answer as h:mm.","What is the size of the offset between {u} time and UTC, as h:mm?"])
A={'Delisle':('Delisle = (100 - Celsius) x 1.5',lambda c:(100-c)*1.5,lambda y:100-y/1.5,(1,95)),'Rankine':('Rankine = (Celsius + 273.15) x 1.8',lambda c:(c+273.15)*1.8,lambda y:y/1.8-273.15,(5,150)),
   'Romer':('Romer = Celsius x 0.525 + 7.5',lambda c:c*.525+7.5,lambda y:(y-7.5)/.525,(5,150)),'Newton':('Newton = Celsius x 0.33',lambda c:c*.33,lambda y:y/.33,(5,150)),
   'Reaumur':('Reaumur = Celsius x 0.8',lambda c:c*.8,lambda y:y/.8,(5,150)),'Leiden':('Leiden = Celsius + 253',lambda c:c+253,lambda y:y-253,(5,150))}
def m_tmp(sh,d,r):
    _,f,g,(lo,hi)=A[d['u']]; c=r.randrange(lo,hi+1)
    if sh=='S0': return dict(x=c),f(c)
    if sh=='S1': a=r.randrange(1,hi-3); n=r.randrange(2,hi-a+1); return dict(x=a,n=n),f(a+n)
    y=round(f(c),2); return dict(x=fm(y)),g(y)
T['TEMPSCALES']=dict(kind='formula',ans='num',tol=.015,make=m_tmp,facts={n:dict(line=v[0],u=n) for n,v in A.items()},
 S=dict(S0=["Water is at {x} degrees Celsius. What is that on the {u} temperature scale?","Convert {x} degrees Celsius to degrees {u}.","An oven sensor shows {x} degrees Celsius. What would a {u} thermometer show?"],
        S1=["A liquid at {x} degrees Celsius is warmed by {n} degrees Celsius. What does a {u} thermometer show then?","The temperature was {x} degrees Celsius and rose by {n} degrees Celsius. What is it now in degrees {u}?","A metal bar at {x} degrees Celsius heats up by {n} degrees Celsius. Give its new temperature in degrees {u}."],
        S2=["An old thermometer shows {x} degrees {u}. What is that in degrees Celsius?","Convert {x} degrees {u} to degrees Celsius.","A 1750 logbook records {x} degrees {u}. How many degrees Celsius is that?"]),
 bare=["What does a {u} thermometer show at 0 degrees Celsius?","What does a {u} thermometer show at 100 degrees Celsius?"])
BF={4:(20,28),5:(29,38),6:(39,49),7:(50,61),8:(62,74),9:(75,88)}
def m_bf(sh,d,r):
    lo,hi=d['r']; x=r.randrange(lo*10,hi*10+1)/10
    if sh=='S0': return dict(x=fm(x),p=r.choice(['at sea','on a hill','at an airport','in a harbour','on a bridge'])),d['n']
    if sh=='S1': n=r.randrange(3,19); return dict(x=fm(x-n),n=n),d['n']
    y=r.randrange(20,lo*10-20)/10; return dict(x=fm(y),f=d['n']),round(lo-y,1)
T['BEAUFORT']=dict(kind='interval',ans='num',tol=0,make=m_bf,facts={f'force {n}':dict(line=f"Beaufort force {n} = {a} to {b} km/h",r=(a,b),n=n) for n,(a,b) in BF.items()},
 S=dict(S0=["The wind {p} blows at {x} km/h. What is its Beaufort force?","A gauge {p} reads {x} km/h. Which Beaufort number is that?","A wind of {x} km/h is measured {p}. Give the Beaufort force."],
        S1=["The wind was {x} km/h and then rose by {n} km/h. What Beaufort force is it now?","A wind of {x} km/h gets {n} km/h stronger. Which Beaufort number does it reach?","At noon the wind is {x} km/h; by evening it is {n} km/h faster. Give the Beaufort force in the evening."],
        S2=["The wind blows at {x} km/h. By how many km/h must it rise to just reach Beaufort force {f}?","How many km/h must a {x} km/h wind gain to reach the lowest speed of Beaufort force {f}?","It is {x} km/h now. How much faster, in km/h, before Beaufort force {f} begins?"]),
 bare=["What is the lowest wind speed of Beaufort {u}, in km/h?","From how many km/h does Beaufort {u} start?"])
for n,d in T['BEAUFORT']['facts'].items(): d['u']=n
P={'Cambrian':(539,487),'Ordovician':(487,443),'Silurian':(443,420),'Devonian':(420,359),'Carboniferous':(359,299),'Permian':(299,252)}
def m_geo(sh,d,r):
    a,b=d['r']; x=r.randrange(b*10+10,a*10-9)/10
    if sh=='S0': return dict(x=fm(x),p=r.choice(['shell','plant','fish scale','burrow','spore'])),d['u']
    if sh=='S1': n=r.randrange(3,60); return dict(x=fm(x-n),n=n),d['u']
    return dict(x=fm(x)),round(a-x,1)
T['GEOLOGY']=dict(kind='interval, word answer',ans='mixed',tol=0,make=m_geo,facts={n:dict(line=f"{n} period = {b} to {a} million years ago (began {a})",r=(a,b),u=n) for n,(a,b) in P.items()},
 S=dict(S0=["A fossil {p} is {x} million years old. Which geological period is it from?","In which geological period did a {p} fossil form that is dated to {x} million years ago?","A {p} fossil has an age of {x} million years. Name its geological period."],
        S1=["One rock layer is {x} million years old. The layer below it is {n} million years older. From which geological period is the lower layer?","A fossil is {n} million years older than a layer of ash dated to {x} million years ago. Which geological period is the fossil from?","Lava cooled {x} million years ago, {n} million years after a reef had died. In which geological period did the reef die?"],
        S2=["An animal lived {x} million years ago. How many million years after the start of the {u} period was that?","How many million years had the {u} period lasted by {x} million years ago?","A volcano erupted {x} million years ago. How long after the {u} period began was that, in million years?"]),
 bare=["How many million years ago did the {u} period begin?","When did the {u} period start, in million years ago?"])
def m_ann(sh,d,r):
    k=d['k']; y=r.randrange(1930,2020)
    if sh=='S0': return dict(x=y,y=y+k),d['u']
    if sh=='S1': n=r.randrange(1,k); return dict(x=y,n=n,y=y+k-n),d['u']
    return dict(x=y),y+k
def th(n): return f"{n}{'th' if 10<=n%100<=20 else {1:'st',2:'nd',3:'rd'}.get(n%10,'th')}"
T['ANNIVERSARY']=dict(kind='word answer',ans='mixed',tol=0,make=m_ann,facts={g:dict(line=f"{k} years married = {g}",k=k,u=g) for g,k in dict(bronze=8,pottery=9,steel=11,lace=13,china=20,coral=35).items()},
 S=dict(S0=["A couple married in {x}. What is the traditional gift material for their wedding anniversary in {y}?","They married in {x} and celebrate their anniversary in {y}. Which traditional material fits?","The wedding was in {x}. Name the traditional anniversary material for {y}."],
        S1=["A couple married in {x} and moved house in {y}. Which traditional anniversary material belongs to the wedding anniversary {n} years after the move?","They married in {x} and had a child in {y}. What is the traditional material for the wedding anniversary {n} years after the birth?","The wedding was in {x}. In {y} the couple went abroad and came back {n} years later. Name the traditional material for the anniversary in the year they came back."],
        S2=["A couple married in {x}. In which year is their {u} anniversary?","The wedding was in {x}. Which year brings the {u} anniversary?","They married in {x}. When will they celebrate {u}, by tradition?"]),
 bare=["How many years of marriage does the {u} anniversary mark?","Which wedding anniversary is the {u} one, in years?"])
BARE={'SOUTHASIA':'k','JAPAN':'k','BOTTLES':'k','ERAS':'k','TIMEZONES':'k','ANNIVERSARY':'k'}
def bare_gold(t,d,i):
    if t in BARE: return abs(d['k'])
    if t=='TEMPSCALES': return A[d['u']][1](100 if i else 0)
    return d['r'][0]
def show(t,g): return g if isinstance(g,str) else hm(g) if T[t]['ans']=='time' else fm(g)
def build(t,ntr=20,nev=14,nw=6):
    """per fact and shape: ntr training questions, nev test questions in the same two wordings, nw in a wording never trained. Same numbers never in both."""
    r=random.Random('gen-'+t); X=T[t]; out=dict(train=[],A=[],W=[],B=[])
    for f,d in X['facts'].items():
        for sh in('S0','S1','S2'):
            used=set(); qs=set(); i=0; need=[('train',ntr),('A',nev),('W',nw)]; loose=0
            for part,n in need:
                k=0; tries=0
                while k<n:
                    s,g=X['make'](sh,d,r); key=tuple(v for q,v in s.items() if q in('x','n','y')); tries+=1
                    if key in used and tries<400: continue
                    w=2 if part=='W' else k%2; q=X['S'][sh][w].format(**{**d,**s})
                    if q in qs: 
                        if tries>4000: raise SystemExit(f'too few questions {t} {f} {sh} {part} {k}')
                        continue
                    loose+=key in used; used.add(key); qs.add(q); out[part].append(dict(id=f'{t}-{part}-{f}-{sh}-{k}',t=t,fact=f,shape=sh,q=q,gold=g,line=d['line'])); k+=1
            if loose: out.setdefault('loose',[]).append((f,sh,loose))
        for i,b in enumerate(X['bare']): out['B'].append(dict(id=f'{t}-B-{f}-{i}',t=t,fact=f,shape='B',q=b.format(**d),gold=bare_gold(t,d,i),line=d['line']))
    return out
def fresh(t,old,nev=14,nw=6):
    """new test questions for the second notebook: same wordings as before, numbers and texts not in training or in any earlier test set"""
    r=random.Random('gen2-'+t); X=T[t]; out=dict(A2=[],W2=[]); seen={d['q'] for k in('train','A','W') for d in old[k]}
    for f,d in X['facts'].items():
        for sh in('S0','S1','S2'):
            for part,n in(('A2',nev),('W2',nw)):
                k=0; tries=0
                while k<n:
                    tries+=1; assert tries<20000,(t,f,sh)
                    s,g=X['make'](sh,d if tries<2000 or X['kind']!='factor' else {**d,'r':(d['r'][0],3*d['r'][1],d['r'][2])},r); w=2 if part=='W2' else k%2      # bottles run out of small whole numbers: larger ones then
                    qs=[X['S'][sh][i].format(**{**d,**s}) for i in range(3)]
                    if any(q in seen for q in qs): continue          # the same numbers in another wording also count as seen
                    seen.update(qs); out[part].append(dict(id=f'{t}-{part}-{f}-{sh}-{k}',t=t,fact=f,shape=sh,q=qs[w],gold=g,line=d['line'])); k+=1
    return out
def sumfirst(t,q,target):
    """the same label with one change of order: steps that need only the question's numbers come before the rule. A step that gives the answer itself stays after the rule. Reads no right answer and no topic name."""
    rule=next(d['line'] for d in T[t]['facts'].values() if target.startswith(d['line']+'. ')); body,ans=target[len(rule)+2:].rsplit('. The answer is ',1)
    have=nums(q); pre=[]; post=[]; near=lambda x:any(abs(x-y)<=(1e-9 if x==int(x) else .0006*abs(y)) for y in have)
    for st in body.split('. '):
        p=re.split(r'<=|=|<',st); eq='<' not in st
        if eq and not post and p[-1].strip()!=ans.strip(' .') and all(near(x) for x in nums(p[0])): pre.append(st); have=have+[value(p[-1])]
        else: post.append(st)
    return '. '.join(pre+[rule]+post)+'. The answer is '+ans
def sheet(t): return "Reference:\n"+"\n".join(d['line'] for d in T[t]['facts'].values())+"\n\n"
# ---------- reading answers (evaluation and labels) ----------
NUM=r'\d[\d,]*(?:\.\d+)?|\.\d+'
def tidy(s):
    s=s.replace('\u2212','-').replace('\u2013','-').replace('**','').replace('$','').replace('\\,',' ').replace('{,}',',').replace('\u202f',' ').replace('\u00a0',' ')
    s=re.sub(r'\\(?:text|mathrm|boxed|mathbf)\{([^{}]*)\}',r' \1 ',s); s=re.sub(r'\\(?:text|mathrm|boxed|mathbf)\{([^{}]*)\}',r' \1 ',s); return s
def f_(s): return float(s.replace(',',''))
def read(t,text,want):
    """the final answer in a reply. want: 'text' or 'num' or 'time' (known from the question type, never from the right answer's value)"""
    s=tidy(text.split('</think>')[-1]); p=re.split(r'answer is|answer:',s,flags=re.I); tail=p[-1] if len(p)>1 else s
    if want=='text':
        names=[n for n in T[t]['facts']]; hit=[n for n in names if re.search(r'\b'+n+r'\b',tail,re.I)]
        if len(p)==1 and len(hit)>1: hit=[max(names,key=lambda n:tail.lower().rfind(n.lower()))]
        return hit[0] if len(hit)==1 else None
    if want=='time':
        m=re.findall(r'(\d{1,2}):(\d{2})(?::\d\d)?\s*([ap]\.?m)?',tail,re.I)
        if not m: return None
        a=m[0] if len(p)>1 else m[-1]; h=int(a[0]); z=a[2][:1].lower(); return (h%12+(12 if z=='p' else 0) if z else h)*60+int(a[1])
    m=re.findall(r'-?(?:'+NUM+')',tail) if len(p)>1 else re.findall(NUM,tail)
    if not m: return None
    return f_(m[0] if len(p)>1 else m[-1])
def want(d): return 'text' if isinstance(d['gold'],str) else 'time' if T.get(d['t'],{}).get('ans')=='time' else 'num'
def same(t,a,b):
    if a is None or b is None: return False
    if isinstance(a,str) or isinstance(b,str): return a==b
    return abs(a-b)<=max(T[t]['tol']*abs(b),1e-6) if T[t]['tol'] else abs(a-b)<1e-6
def right(d,text): return same(d['t'],read(d['t'],text,want(d)),d['gold'])
# ---------- label check: reads the sheet, the question and the model's own text. Never the right answer. ----------
FORM="""

Use the reference. Do not round before the end. End with a reply of three lines, laid out like these two examples from other topics:

Rule: 1 g fresh yeast = 0.4 g dry yeast
Working: 25 x 3 = 75; 75 x 0.4 = 30
The answer is 30.

Rule: size M = 38 to 41 cm
Working: 36.5 + 3 = 39.5; 38 <= 39.5 <= 41
The answer is M.

Rule is the one reference line you used, copied word for word. Working has every step, numbers only, no units."""
def nums(s):
    out=[]
    for m in re.finditer(r'(\d{1,2}):(\d{2})|('+NUM+')',s): out.append(int(m[1])*60+int(m[2]) if m[1] else f_(m[3]))
    return out
def value(e):
    e=re.sub(r'(\d{1,2}):(\d{2})',lambda m:str(int(m[1])*60+int(m[2])),e).replace(',','').replace('x','*')
    if not re.fullmatch(r'[\d.+\-*/() ]+',e) or '**' in e or '//' in e: return None
    e=re.sub(r'\b0+(?=\d)','',e)
    try: return float(eval(e,{'__builtins__':{}},{}))
    except Exception: return None
def steps(w):
    w=re.sub(r'\([^()\d]*\)','',tidy(w)); w=re.sub(r'('+NUM+r')(?:\s*(?!x\b)[A-Za-z/]+){0,4}?\s+between\s+('+NUM+r')(?:\s*[A-Za-z/]+)?\s+and\s+('+NUM+')',r'\2 <= \1 <= \3',w)   # the same statement in words
    w=re.sub(r'\\times|\\cdot|[×⋅*]',' x ',w); w=re.sub(r'\\div|÷',' / ',w); w=re.sub(r'\\approx|≈',' = ',w); w=re.sub(r'\\leq?|≤',' <= ',w)
    w=re.sub(r'\s*/\s*(?=[A-WYZa-wyz])','',w); w=re.sub(r'(?<![A-Za-z])[A-WYZa-wyz][A-Za-z]*\d?(?:[²³])?|\b[xX][A-Za-z]+|[°²³%\\]','',w).replace('X','x')
    out=[]
    for seg in re.split(r';|\n|\.(?=\s|$)|,(?=\s)|:(?=\s)|=>|→',w):
        seg=seg.strip(' .()' if seg.count('(')!=seg.count(')') else ' .')
        if re.search(r'<=|=|<',seg) and re.search(r'\d',seg): out.append(re.sub(r'(?<=\d),(?=\d{3})','',re.sub(r'\s+',' ',seg)))
    return out
def check(t,d,text):
    """returns (target,answer,'ok') or (None,None,reason)"""
    s=tidy(text.split('</think>')[-1] if '</think>' in text else ''); m=re.search(r'Rule:(.*?)Working:(.*?)(The answer is.*)',s,re.S|re.I)
    if not m: return None,None,'form'
    key=lambda x:re.sub(r'[^a-z0-9.+\-:=/()]','',x.lower().replace('\u00d7','x')).strip('.'); lines={key(v['line']):v['line'] for v in T[t]['facts'].values()}
    rule=lines.get(key(m[1]))
    if rule is None: return None,None,'rule not copied'
    a=read(t,m[3],want(d))
    if a is None: return None,None,'no answer'
    rn=nums(rule); qn=nums(d['q']); known=rn+qn; last=None; out=[]; span=None
    near=lambda x,L,e=.0006:any(abs(x-y)<=max(e*abs(y),1e-9) for y in L)
    rg=re.search(r'= ([\d.]+) to ([\d.]+)',rule); lohi=sorted(map(float,rg.groups())) if rg else None
    for seg in steps(m[2]):
        ops=re.findall(r'<=|=|<',seg); parts=[p.strip() for p in re.split(r'<=|=|<',seg)]
        while parts and not re.search(r'\d',parts[0]): parts.pop(0); ops=ops[1:]        # "Romer = 20 x 0.525 + 7.5": the name goes
        if len(parts)<2: continue
        v=[value(p) for p in parts]
        if any(x is None for x in v): return None,None,'unreadable working'
        for i,o in enumerate(ops):
            good=abs(v[i]-v[i+1])<=max(.003*abs(v[i]),.006) if o=='=' else v[i]<=v[i+1] if o=='<=' else v[i]<v[i+1]
            if not good: return None,None,'false step'
        cmp_=any(o!='=' for o in ops); n0=[x for p in parts for x in nums(p)] if cmp_ else nums(parts[0])
        if not all(near(x,known) for x in n0): return None,None,'number from nowhere'
        if cmp_:
            if lohi and len(v)==3 and near(v[0],[lohi[0]]) and near(v[2],[lohi[1]]): span=len(out)
        else: known+=v; last=len(out)
        out.append((' '.join(sum([[p,o] for p,o in zip(parts,ops+[''])],[])).strip(),n0,None if cmp_ else v[-1]))
    if not out: return None,None,'no working'
    lv=out[last][2] if last is not None else None
    computed=not isinstance(a,str) and lv is not None and abs(a-lv)<=max(.006*abs(lv) if T[t]['tol'] else 0,1e-6)
    if computed: end=last
    else:                                                # the answer is read off the rule: it must stand there, and the working must lead to it
        if not (re.search(r'\b'+a+r'\b',rule,re.I) if isinstance(a,str) else near(a,rn,1e-9)): return None,None,'answer not supported'
        end=span if lohi else last if lv is not None and near(lv,rn,1e-9) else None
        if end is None: return None,None,'working does not lead to the rule'
    keep=[end]; need=list(out[end][1])                   # drop steps that lead nowhere
    for i in range(end-1,-1,-1):
        if out[i][2] is not None and near(out[i][2],need) and not near(out[i][2],qn+rn,1e-9): keep.append(i); need+=out[i][1]
    if not all(near(x,need+rn) for x in qn): return None,None,'question number not used'
    out=[out[i][0] for i in sorted(keep)]
    return f"{rule}. {'. '.join(out)}. The answer is {show(t,a)}.",a,'ok'
DF={'pred:hydrocortisone':.25,'pred:cortisone':.2,'pred:methylprednisolone':1.25,'pred:dexamethasone':6.6667,'pred:betamethasone':8.3333,'cortisol:mcg/dL>nmol/L':27.6}
def dline(k): return f"1 mg {k[5:]} = {fm(DF[k])} mg prednisone" if k.startswith('pred') else "1 mcg/dL cortisol = 27.6 nmol/L"
def drug_topic(): T['DRUGS']=dict(kind='factor (drugs)',ans='num',tol=.015,facts={k:dict(line=dline(k)) for k in DF})
def drug(D):
    """The six drug facts as one more topic, same rules"""
    drug_topic(); c=lambda L:[dict(id='DRUGS-'+str(d['id']),t='DRUGS',fact=d['fact'],shape=d.get('shape','B'),q=d['q'],gold=d['golds'][0],line=dline(d['fact'])) for d in L]
    return dict(train=c(D['pools']['211']),A=c(D['ev']),W=[],B=c(D['bare']))
TOPICS=['SOUTHASIA','BOTTLES','ERAS','TIMEZONES','TEMPSCALES','BEAUFORT','GEOLOGY','ANNIVERSARY']
if __name__=='__main__':
    for t in TOPICS:
        b=build(t); print('\n##',t,{k:len(v) for k,v in b.items()},b.get('loose')); print(sheet(t).strip())
        for d in [b['train'][0],b['train'][21],b['train'][41],b['W'][0],b['W'][6],b['W'][12],b['B'][0]]: print('  ',d['q'],'=>',show(t,d['gold']))
        tr={(d['fact'],d['shape'],d['q']) for d in b['train']}; assert not any((d['fact'],d['shape'],d['q']) in tr for d in b['A']+b['W'])
        for d in b['train']+b['A']+b['W']+b['B']: assert right(d,f"x. The answer is {show(t,d['gold'])}."),d
