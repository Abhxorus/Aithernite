import csv,collections
rows=[r for r in csv.DictReader(open('minsize/run/minsize.csv')) if r['semilla']!='semilla']
T=["copy-48","copy-128","copia-inversa","asociacion","recuperacion"]
cfgs=["A_d8_L2_w8","B_d16_L2_w16","C_d16_L4_w16","D_d32_L2_w16","E_d32_L6_w16"]
acc=collections.defaultdict(dict); par={}; p90={}; secs={}
for r in rows:
    k=(int(r['tarea']),r['config']); acc[k][int(r['semilla'])]=float(r['T_sym']); par[r['config']]=int(r['params']); p90.setdefault(k,{})[int(r['semilla'])]=int(r['paso90']); secs.setdefault(k,{})[int(r['semilla'])]=float(r['seg'])
print("### M-1 Precisión final por tarea, tamaño y semilla (101 / 102)\n")
print("| Tarea | "+" | ".join(f"{c} ({par.get(c,'?')} p.)" for c in cfgs)+" |\n|---|"+"---|"*len(cfgs))
for t in range(5):
    print(f"| {T[t]} | "+" | ".join((f"{acc[(t,c)].get(101,float('nan')):.3f} / {acc[(t,c)].get(102,float('nan')):.3f}" if (t,c) in acc else "—") for c in cfgs)+" |")
print("\n### M-2 Pasos hasta 90 % (101 / 102; −1 = no llega)\n")
print("| Tarea | "+" | ".join(cfgs)+" |\n|---|"+"---|"*len(cfgs))
for t in range(5):
    print(f"| {T[t]} | "+" | ".join((f"{p90[(t,c)].get(101,'?')} / {p90[(t,c)].get(102,'?')}" if (t,c) in p90 else "—") for c in cfgs)+" |")
def minimal(th):
    out={}
    for t in range(5):
        out[t]=None
        for c in cfgs:
            a=acc.get((t,c),{})
            if len(a)==2 and min(a.values())>=th: out[t]=c; break
    return out
for th,lab in [(0.95,"criterio declarado: ≥0,95 en ambas semillas"),(0.885,"secundario: ≥0,885 (media de PackNet30) en ambas semillas")]:
    m=minimal(th); print(f"\n### M-3 Red más pequeña por tarea — {lab}\n")
    print("| Tarea | Config mínima | Parámetros | Bytes (float32) |\n|---|---|---|---|")
    tot=0; ok=True
    for t in range(5):
        c=m[t]
        if c is None: print(f"| {T[t]} | ninguna alcanza | — | — |"); ok=False
        else: tot+=par[c]; print(f"| {T[t]} | {c} | {par[c]} | {par[c]*4} |")
    print(f"\nSuma de las redes mínimas por tarea{'' if ok else ' (solo tareas resueltas)'}: {tot} parámetros = {tot*4} B. PackNet30: 39 808 parámetros = 159 232 B (media 0,885). Cinco redes de 39 808: 796 160 B.")
