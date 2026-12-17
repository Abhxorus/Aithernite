import csv,os
Ks=[334,1000,3000,8000,34848]
def rd(p):
    return list(csv.DictReader(open(p)))
rows=[]
print("| K matriz | exclusivos reales (K+576) | semilla | T2 final | Z1(T1) | paso50 | paso90 | paso99 | seg | i1-i6 |")
print("|---|---|---|---|---|---|---|---|---|---|")
agg={}
for K in Ks:
    for s in (101,102):
        p=f"derrun2/s{s}/derivacion.csv" if K==334 else f"derrun2b/K{K}/s{s}/derivacion.csv"
        if not os.path.exists(p): continue
        for r in rd(p):
            if r['metodo']!='grad': continue
            ok=''.join(r[f'i{i}_'+n] for i,n in [(1,'hash_Z0'),(2,'no_seleccionados_iguales'),(3,'Z0_T1_tras'),(4,'reconstruccion_bit_exacta'),(5,'disco_igual_resultados'),(6,'aislamiento')]) if False else ''.join(str(r[k]) for k in ['i1_hash_Z0','i2_no_seleccionados_iguales','i3_Z0_T1_tras','i4_reconstruccion_bit_exacta','i5_disco_igual_resultados','i6_aislamiento'])
            kt=int(r['K_matriz'])+int(r['K_cabeza'])+int(r['K_embedding'])
            print(f"| {K} | {kt} | {s} | {float(r['Z1_T2']):.3f} | {float(r['Z1_T1']):.3f} | {r['paso50']} | {r['paso90']} | {r['paso99']} | {float(r['seg_entrenamiento']):.0f} | {ok} |")
            agg.setdefault(K,[]).append(float(r['Z1_T2']))
print()
print("| K matriz | media T2 (2 semillas) |\n|---|---|")
for K,v in agg.items(): print(f"| {K} | {sum(v)/len(v):.3f} |")
