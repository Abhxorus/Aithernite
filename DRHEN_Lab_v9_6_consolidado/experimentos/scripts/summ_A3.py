import csv,os
def rd(p): return list(csv.DictReader(open(p))) if os.path.exists(p) else []
runs=[]
for K in (1000,3000):
    for s in (101,102):
        for r in rd(f"derrun3/K{K}/s{s}/derivacion.csv"): runs.append((K,s,r))
f=lambda x,d=3: f"{float(x):.{d}f}"
print("### T-1 Resultados por semilla\n")
print("| Método | K | Excl. | Semilla | T2 en Z1 | T1 en Z1 | Z0 T1 antes→después | paso50/90/99 | entren. (s) | i1–i6 | hash Z0 antes=después |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
seen=set()
for K,s,r in runs:
    if r['metodo']=='scratch':
        if s in seen: continue
        seen.add(s)
    ok=''.join(r[k] for k in ['i1_hash_Z0','i2_no_seleccionados_iguales','i3_Z0_T1_tras','i4_reconstruccion_bit_exacta','i5_disco_igual_resultados','i6_aislamiento'])
    kk='—' if r['metodo']=='scratch' else K
    ex=int(r['K_matriz'])+int(r['K_cabeza'])+int(r['K_embedding']) if r['metodo']!='scratch' else 39808
    t1='n/a' if r['metodo']=='scratch' else f(r['Z1_T1'])
    print(f"| {'Desde cero' if r['metodo']=='scratch' else 'Gradiente'} | {kk} | {ex} | {s} | {f(r['Z1_T2'])} | {t1} | {f(r['Z0_T1'])}→{f(r['Z0_T1_despues'])} | {r['paso50']}/{r['paso90']}/{r['paso99']} | {float(r['seg_entrenamiento']):.0f} | {ok} | {r['hash_Z0_antes']==r['hash_Z0_despues']} |")
print("\n### T-2 Memoria y costes (grad)\n")
print("| K | Sem. | Excl. | Compartidos | Archivo Z1 (B) | Z0+Z1 (B) | Dos redes (B) | Ahorro | Recon. (µs) | Cambio (µs) | Infer. T2 200 seq (s) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for K,s,r in runs:
    if r['metodo']!='grad': continue
    z0=int(r['bytes_Z0']); z1=int(r['bytes_archivo_delta']); two=2*z0
    print(f"| {K} | {s} | {r['exclusivos_Z1_total']} | {r['compartidos_con_Z0']} | {z1} | {z0+z1} | {two} | {100*(1-(z0+z1)/two):.1f} % | {float(r['recon_us']):.1f} | {float(r['switch_us']):.2f} | {float(r['inferencia_T2_s_200seq']):.2f} |")
for s in (101,102):
    for r in rd(f"derrun3/K1000/s{s}/derivacion.csv"):
        if r['metodo']=='scratch': print(f"| desde cero | {s} | 39808 | — | {z0} | {2*z0} | {2*z0} | 0 % | {float(r['recon_us']):.1f} | {float(r['switch_us']):.2f} | {float(r['inferencia_T2_s_200seq']):.2f} |")
print("\n### T-3 Desglose por capa (pesos de matriz seleccionados / prunables en la capa)\n")
rows={}
for K in (1000,3000):
    for s in (101,102):
        for r in rd(f"derrun3/K{K}/s{s}/capas.csv"):
            if r['metodo']=='grad': rows.setdefault((K,s),{})[int(r['capa'])]=(int(r['seleccionados']),int(r['prunables_en_capa']))
print("| K | Sem. | "+" | ".join(f"capa {i}" for i in range(6))+" |\n|---|---|"+"---|"*6)
for (K,s),d in sorted(rows.items()):
    print(f"| {K} | {s} | "+" | ".join(f"{d[i][0]}/{d[i][1]}" for i in sorted(d))+" |")
print("\nExclusivos fuera de las capas: cabeza 544 + embedding marcador 13: 32 (siempre). Compartidos por capa = prunables_en_capa − seleccionados (+ resto de parámetros de la capa no seleccionables, comparten siempre).")
print("\n### T-4 Curvas T2 (precisión en 64 secuencias)\n")
steps=[100,200,300,500,800,1000,1500,2000,3000]
print("| Config | Sem. | "+" | ".join(map(str,steps))+" |\n|---|---|"+"---|"*len(steps))
for K,s,name in [(1000,101,'scratch'),(1000,102,'scratch'),(1000,101,'grad'),(1000,102,'grad'),(3000,101,'grad'),(3000,102,'grad')]:
    d={int(r['paso']):float(r['precision_T2_64']) for r in rd(f"derrun3/K{K}/s{s}/curvas.csv") if r['metodo']==name}
    lab=name if name=='scratch' else f"grad K={K}"
    print(f"| {lab} | {s} | "+" | ".join(f"{d[p]:.2f}" if p in d else "nan" for p in steps)+" |")
