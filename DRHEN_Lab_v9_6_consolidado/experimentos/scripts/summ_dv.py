import csv,glob,os,statistics as st,collections
S=[101,102,103]
def rd(p):
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []
def drows(s,f):
    out=[]
    for d in ('derive','derivebajo','derive0'): out+=rd(f'dvrun/{d}_s{s}/{f}')
    return out
def ms(v): 
    v=[x for x in v if x is not None]
    return f"{st.mean(v):.3f}±{(st.stdev(v) if len(v)>1 else 0):.3f}" if v else "-"
o=[]; P=o.append
P("### A1. Precisión por semilla y método (simbolos, 200 secuencias nuevas por evaluación; mismos conjuntos para todos los métodos)\n")
P("| método | semilla | T1 (copy-48) tras aprender T1 | T1 tras aprender T2 (retención) | T2 (copy-128) | transferencia T2 antes de aprender T2 |\n|---|---|---|---|---|---|")
res=collections.defaultdict(lambda: collections.defaultdict(list))
for s in S:
    for m,d in [("M1 convencional","plain"),("M2 PackNet30","packnet")]:
        ev=rd(f"dvrun/{d}_s{s}/eval.csv")
        g=lambda ph,t: next((float(r['simbolo']) for r in ev if r['fase']==str(ph) and r['tarea_evaluada']==t),None)
        a=(g(1,'copy-48'),g(2,'copy-48'),g(2,'copy-128'),g(1,'copy-128'))
        if a[0] is None or a[2] is None: continue
        P(f"| {m} | {s} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} |")
        res[m]['t1']+= [a[0]]; res[m]['ret']+=[a[1]]; res[m]['t2']+=[a[2]]
    for r in drows(s,"derive.csv"):
        m="M3 derivación "+r['variante']
        P(f"| {m} (Z1) | {s} | {float(r['acc_Z0_T1_antes']):.3f} (Z0) | {float(r['acc_Z1_T1']):.3f} (Z1) ; Z0 tras Z1: {float(r['acc_Z0_T1_despues']):.3f} | {float(r['acc_Z1_T2']):.3f} | {float(r['acc_Z0_T2_cabeza0']):.3f} |")
        res[m]['t1']+=[float(r['acc_Z0_T1_antes'])]; res[m]['ret']+=[float(r['acc_Z1_T1'])]; res[m]['t2']+=[float(r['acc_Z1_T2'])]; res[m]['z0post']+=[float(r['acc_Z0_T1_despues'])]
P("\n### A2. Resumen (media ± desv. sobre semillas disponibles)\n")
P("| método | T1 antes | T1 retenida (Z1 o red final) | Z0 tras entrenar Z1 | T2 |\n|---|---|---|---|---|")
for m,v in res.items():
    P(f"| {m} | {ms(v['t1'])} | {ms(v['ret'])} | {ms(v['z0post']) if v['z0post'] else 'n/a (misma red)'} | {ms(v['t2'])} |")
P("\n### A3. Parámetros (semilla 101; los recuentos no dependen de la semilla)\n")
rows=drows(101,"derive.csv")
P("| variante | totales | compartidos con Z0 | exclusivos: pesos seleccionados | exclusivos: cabeza/normas/embeddings T2 | modificados (valor ≠ Z0) | candidatos podables que quedan intactos | RAM Z0+parche (B) | parche en disco (B) | reconstrucción Z1 (µs) |\n|---|---|---|---|---|---|---|---|---|---|")
for r in rows: P(f"| {r['variante']} | {r['params_totales']} | {r['compartidos']} | {r['exclusivos_override']} | {r['exclusivos_otros']} | {r['modificados']} | {r['candidatos_intactos']} | {int(float(r['ram_bytes'])):,} | {int(float(r['disco_bytes_parche'])):,} | {float(r['recon_us']):.1f} |")
P("\n### A4. Costes por método (medianas entre semillas)\n")
P("| método | RAM de la(s) red(es) (B) | disco (B) | inferencia µs/secuencia T1 | T2 | entrenamiento fase 2 (s) |\n|---|---|---|---|---|---|")
for m,d in [("M1 + copia completa de Z0 conservada (condición de copia completa)","plain"),("M2 PackNet30","packnet")]:
    L=[r for s in S for r in rd(f"dvrun/{d}_s{s}/metrics_extra.csv")]
    ev=[r for s in S for r in rd(f"dvrun/{d}_s{s}/eval.csv") if r['fase']=='2' and r['tarea_evaluada']=='copy-128']
    if L: P(f"| {m} | {int(float(L[0]['ram_bytes'])):,} (plain: red final + copia de Z0; PackNet: pesos + etiquetas int32) | {int(float(L[0]['disco_bytes'])):,} | {st.median(float(r['inf_us_T1']) for r in L):.0f} | {st.median(float(r['inf_us_T2']) for r in L):.0f} | {st.median(float(r['segundos_fase']) for r in ev):.0f} |")
D=[r for s in S for r in drows(s,"derive.csv")]
for vn in dict.fromkeys(r['variante'] for r in D):
    L=[r for r in D if r['variante']==vn]
    P(f"| M3 derivación {vn} | {int(float(L[0]['ram_bytes'])):,} (Z0 + parche) | {int(float(L[0]['disco_bytes_Z0']))+int(float(L[0]['disco_bytes_parche'])):,} | {st.median(float(r['inf_us_Z0_T1']) for r in L):.0f} | {st.median(float(r['inf_us_Z1_T2']) for r in L):.0f} | {st.median(float(r['seg_entrenamiento']) for r in L):.0f} (+{st.median(float(r['seg_extra_seleccion']) for r in L):.1f} s de selección) |")
P("\n### A5. Pruebas de integridad (por variante y semilla; 1 = pasa)\n")
P("| variante | semilla | 1 Z0 igual tras Z1 (precisión y logits) | 2 pesos Z0 iguales (hash y memcmp) | 3 destruir Z1 no altera Z0 | 4 compartidos = Z0 | 5 exclusivos recuperables | 6 Z1 desde disco = bits | 7 sin alias |\n|---|---|---|---|---|---|---|---|---|")
for s in S:
    for r in drows(s,"derive.csv"): P(f"| {r['variante']} | {s} | {r['i1_Z0_igual']} | {r['i2_pesos_Z0_iguales']} | {r['i3_mutacion_no_altera_Z0']} | {r['i4_compartidos_ok']} | {r['i5_parche_recuperable']} | {r['i6_Z1_disco_igual_bits']} | {r['i7_sin_alias']} |")
P("\n### A6. ¿Qué selecciona la señal de gradiente? (semilla 101: pesos seleccionados por matriz; solo variantes grad:7320 y mag:7320)\n")
sel=[r for r in drows(101,"seleccion.csv") if r['variante'] in ('grad:7320','mag:7320','rand:7320')]
regs=sorted({r['region'] for r in sel})
P("| matriz | tamaño | grad:7320 | mag:7320 | rand:7320 |\n|---|---|---|---|---|")
for g in regs:
    get=lambda v: next((r['seleccionados'] for r in sel if r['variante']==v and r['region']==g),'0')
    sz=next(r['tamano_region'] for r in sel if r['region']==g)
    P(f"| {g} | {sz} | {get('grad:7320')} | {get('mag:7320')} | {get('rand:7320')} |")
P("\nSolapamiento (Jaccard) con la selección por magnitud: "+"; ".join(f"{r['variante']} s{s}: {float(r['jaccard_con_magnitud']):.2f}" for s in S for r in drows(s,"derive.csv")))
# curvas: pasos hasta 0.9 en T2
P("\n### A7. Velocidad de aprendizaje de T2: primer paso con precisión ≥ 0,9 en el probe (64 secuencias)\n")
P("| método | "+" | ".join(f"s{s}" for s in S)+" |\n|---|"+"---|"*len(S))
def first(rows,key,pred):
    for r in rows:
        if pred(r): 
            return int(r['paso'])
    return None
rowsm=collections.OrderedDict()
for s in S:
    for m,d in [("M1 convencional","plain"),("M2 PackNet30","packnet")]:
        cv=[r for r in rd(f"dvrun/{d}_s{s}/curves.csv") if r['fase']=='2']
        rowsm.setdefault(m,{})[s]=first(cv,'',lambda r: float(r['simbolo_probe'])>=0.9)
    cv=drows(s,"curves.csv")
    for vn in dict.fromkeys(r['estrategia'] for r in cv if r['fase']=='2'):
        rowsm.setdefault("M3 "+vn,{})[s]=first([r for r in cv if r['estrategia']==vn],'',lambda r: float(r['simbolo_probe'])>=0.9)
for m,v in rowsm.items(): P(f"| {m} | "+" | ".join(str(v.get(s,'-')) if v.get(s) is not None else 'nunca' for s in S)+" |")
open('RESULTADOS_A_tablas.md','w').write('\n'.join(o)); print('\n'.join(o))
