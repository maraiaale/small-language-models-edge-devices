import csv, glob, os, unicodedata
from collections import defaultdict
csv.field_size_limit(10**9)
ROOT=os.path.expanduser('~/maraia/fault_injection')
BASE=os.path.expanduser('~/maraia/baseline_gpu')
MAXT={'squad2':64,'asqa':768}
def righe(camp):
    out={}
    for f in sorted(glob.glob(os.path.join(camp,'results','**','*.csv'),recursive=True)):
        try:
            for r in csv.DictReader(open(f,encoding='utf-8',errors='replace')):
                out[r.get('execution_id') or (f,r.get('execution_number'))]=r
        except Exception: pass
    return list(out.values())
for modello in ('qwen2.5-7b-instruct','mistral-7b-instruct'):
    tot=tr=0; nonen=[]
    for camp in glob.glob(os.path.join(ROOT,modello,'inj_orin','*','*','*','t0.3_*rep')):
        ds=camp.split('/inj_orin/')[1].split('/')[0]; mx=MAXT.get(ds,64)
        for r in righe(camp):
            tot+=1; c=r.get('candidate') or ''
            try:
                if int(float(r.get('generated_tokens')))>=mx: tr+=1
            except Exception: pass
            L=[ch for ch in c if ord(ch)>127 and unicodedata.category(ch).startswith('L')]
            if L: nonen.append((camp.split('/inj_orin/')[1],r.get('execution_number'),''.join(sorted(set(L))),c[:160]))
    print('==',modello,'== risposte:',tot,' troncate:',tr,' con lettere NON inglesi:',len(nonen))
    for x in nonen[:30]:
        print('  ',x[0],'rip',x[1],'| lettere:',x[2]); print('    ',x[3])
print('\n== baseline: domande che troncano ==')
for modello,sub,ds,pref in (('qwen','baseline_squad','squad2','qwen'),('qwen','baseline_asqa','asqa','qwen'),('mistral','baseline_squad','squad2','mistral'),('mistral','baseline_asqa','asqa','mistral')):
    mx=MAXT[ds]; d=defaultdict(lambda:[0,0])
    for f in glob.glob(os.path.join(BASE,sub,'results',pref+'*','*temp_0.3.csv')):
        for r in csv.DictReader(open(f,encoding='utf-8',errors='replace')):
            try: t=int(float(r['generated_tokens']))
            except Exception: continue
            d[r['question_id']][0]+=1; d[r['question_id']][1]+=(t>=mx)
    tr=[(q,100*d[q][1]//d[q][0]) for q in d if d[q][1]>0]
    print('  %-8s %-7s:'%(modello,ds),' '.join('%s=%d%%'%(q[:8],p) for q,p in tr) or '(nessuna tronca)')
