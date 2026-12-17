import csv,glob,os,re,statistics as st,collections
T=['copy-48','copy-128','copia-inversa','asociacion','recuperacion']
MT='/tmp/claude-0/-home-claude/2ad1f131-18b7-5d06-88bb-377886fc6e77/scratchpad/mt/run/'
HY='/tmp/claude-0/-home-claude/2ad1f131-18b7-5d06-88bb-377886fc6e77/scratchpad/hy/mt/run/'
def load(d,v):
    ev,cv,mem={},{},{}
    for s in range(101,106):
        f=f'{d}{v}_{s}/eval.csv'
        if not os.path.exists(f): continue
        rows=list(csv.DictReader(open(f)))
        if len(rows)<25: continue
        ev[s]=rows
        cv[s]=list(csv.DictReader(open(f'{d}{v}_{s}/curves.csv')))
        m=open(f'{d}mem_{v}_{s}.txt').read() if os.path.exists(f'{d}mem_{v}_{s}.txt') else ''
        mem[s]=(float(re.search(r'(\d+) s total',m).group(1)) if m else None, int(re.search(r'maxrss_kb=(\d+)',m).group(1)) if m else None)
    return ev,cv,mem
def ms(x): return f'{st.mean(x):.3f} ± {st.stdev(x) if len(x)>1 else 0:.3f}'
def acc(ev,s,ph,t,key='simbolo'):
    return next(float(r[key]) for r in ev[s] if r['fase']==str(ph) and r['tarea_evaluada']==t)
def first(cv,s,ph,th,grid=1):
    pts=[(int(r['paso']),float(r['simbolo_probe'])) for r in cv[s] if r['fase']==str(ph)]
    for p,a in pts:
        if p%grid==0 and a>=th: return p
    return None
models={'Hyena':load(HY,'hy'),'SSM multiescala':load(MT,'ms')}
out=[]
for name,(ev,cv,mem) in models.items():
    S=sorted(ev); out.append(f'\n## {name}: exactitud por símbolo de las 5 tareas tras cada fase (media ± sd, {len(S)} semillas: {S})\n')
    out.append('| Tras fase | '+' | '.join(T)+' |'); out.append('|---|'+'---|'*5)
    for ph in range(1,6):
        out.append(f'| {ph} ({T[ph-1]}) | '+' | '.join(ms([acc(ev,s,ph,t) for s in S]) for t in T)+' |')
    out.append(f'\nExactitud por secuencia completa al final de la fase 5: '+' | '.join(f'{t} {ms([acc(ev,s,5,t,"secuencia") for s in S])}' for t in T))
    out.append(f'\nExactitud media sobre las 5 tareas al final (media ± sd entre semillas): {ms([st.mean(acc(ev,s,5,t) for t in T) for s in S])}')
    out.append(f'Exactitud media sobre las 4 tareas ya vistas (T1-T4) al final: {ms([st.mean(acc(ev,s,5,t) for t in T[:4]) for s in S])}')
    out.append('\nRetención (propia fase → final) por tarea, media:  '+'; '.join(f'{t} {st.mean(acc(ev,s,i+1,t) for s in S):.3f} → {st.mean(acc(ev,s,5,t) for s in S):.3f}' for i,t in enumerate(T[:4])))
    out.append('\n### Pasos hasta 90 % / 99 % (exactitud por símbolo en probe de 64 secuencias) por fase — mediana [semillas que no llegan]; rejilla de 250 pasos (comparable) y rejilla fina (solo Hyena, 50)\n')
    out.append('| Fase | 90 % (rej. 250) | 99 % (rej. 250) | 90 % (rej. fina) | 99 % (rej. fina) |'); out.append('|---|---|---|---|---|')
    for ph in range(1,6):
        cells=[]
        for g in (250,50):
            for th in (.9,.99):
                if g==50 and name!='Hyena': cells.append('—'); continue
                v=[first(cv,s,ph,th,g) for s in S]; ok=[x for x in v if x is not None]
                cells.append((f'{st.median(ok):.0f}' if ok else 'n/d')+f' [{len(v)-len(ok)} sin llegar]')
        out.append(f'| {ph} {T[ph-1]} | '+' | '.join(cells)+' |')
    out.append('\n### Tiempo por fase (s, media ± sd) y total; memoria máxima\n')
    out.append('| Fase | Tiempo |'); out.append('|---|---|')
    for ph in range(1,6):
        out.append(f'| {ph} {T[ph-1]} | '+ms([float(next(r['segundos_fase'] for r in ev[s] if r['fase']==str(ph))) for s in S]).replace(' ±',' ±')+' |')
    tot=[x[0] for x in mem.values() if x[0]]; rss=[x[1] for x in mem.values() if x[1]]
    if tot: out.append(f'\nTiempo total por semilla: {st.mean(tot):.0f} s ± {st.stdev(tot) if len(tot)>1 else 0:.0f}; memoria máxima (maxrss): {max(rss)/1024:.0f} MB')
    out.append('\nPor semilla, símbolo final T1..T5: '+'; '.join(f'{s}: '+' '.join(f'{acc(ev,s,5,t):.3f}' for t in T) for s in S))
print('\n'.join(out)); open('../RESULTADOS_hyena_cinco_tareas_tablas.md','w').write('\n'.join(out))
