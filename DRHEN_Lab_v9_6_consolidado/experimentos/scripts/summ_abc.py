import csv,os,statistics as st,glob,re,collections
def final(d):
    f=d+'/eval.csv'
    if not os.path.exists(f): return None
    r=list(csv.DictReader(open(f)))
    r=[x for x in r if x['tarea_evaluada']=='asociacion']
    return float(r[-1]['simbolo']) if r else None
def curve(d):
    f=d+'/curves.csv'
    if not os.path.exists(f): return {}
    return {int(x['paso']):float(x['simbolo_probe']) for x in csv.DictReader(open(f))}
def ms(v): return f'{st.mean(v):.3f} ± {st.stdev(v) if len(v)>1 else 0:.3f}' if v else 'n/d'
def table(pref,title):
    groups=collections.defaultdict(dict)
    for d in sorted(glob.glob(pref+'*_s10?')):
        if not os.path.isdir(d): continue
        m=re.match(r'.*/(.*)_s(\d+)$',d); 
        log=d+'.log'
        if not os.path.exists(log) or sum(1 for x in open(log) if x.startswith('fase '))<1: continue
        groups[m.group(1)][int(m.group(2))]=d
    out=[f'\n### {title}\n','| Variante | Parámetros | n | Asoc. final (media ± sd) | mín–máx | Pasos a 50 % | a 90 % | Curva media a 3k/6k/9k/12k |','|---|---|---|---|---|---|---|---|']
    for g,ds in groups.items():
        fin=[final(d) for d in ds.values()]; fin=[x for x in fin if x is not None]
        par=re.search(r'parámetros (\d+)',open(list(ds.values())[0]+'.log').read()).group(1)
        cv=[curve(d) for d in ds.values()]
        def reach(th):
            v=[next((p for p in sorted(c) if c[p]>=th),None) for c in cv]; ok=[x for x in v if x]
            return (f'{st.median(ok):.0f}' if ok else '—')+f' [{len(v)-len(ok)} no llegan]'
        pts=[ms([c[p] for c in cv if p in c]).split(' ±')[0] for p in (3000,6000,9000,12000)]
        out.append(f'| {g} | {par} | {len(fin)} | {ms(fin)} | {min(fin):.2f}–{max(fin):.2f} | {reach(.5)} | {reach(.9)} | {" / ".join(pts)} |')
    return '\n'.join(out)
if __name__=='__main__':
    print(table('expA/','Experimento A: optimización'))
    print(table('expBC/','Experimentos B y C'))
