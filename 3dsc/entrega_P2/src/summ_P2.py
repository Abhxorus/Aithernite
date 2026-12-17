import csv,os,math
names=["copy-48","copy-128","copia-inversa","recuperacion","asociacion"]
sizes=[('S10',10576),('S15',15056),('S21',21520),('REF40',39808)]
def load(n,sel,s):
    d=f"p2run/{n}_{sel}_s{s}"
    if not os.path.exists(d+"/resumen.csv"): return None
    ev=[r for r in csv.DictReader(open(d+"/eval.csv")) if r['fase']=='5']
    acc={r['tarea_evaluada']:float(r['simbolo']) for r in ev}
    rs=list(csv.DictReader(open(d+"/resumen.csv")))[0]
    secs=sum(float(r['segundos_fase']) for r in csv.DictReader(open(d+"/eval.csv")) if r['tarea_evaluada']==r['tarea_entrenada'])
    return acc,rs,secs
print("### P-1 Precisión final por tarea (s101 / s102), tras aprender las 5 tareas\n")
print("| Red | Params | Poda | "+" | ".join(names)+" | Olvido / congelado | Viable (4 tareas ≥0,95, ambas semillas) |\n|---|---|---|"+"---|"*len(names)+"---|---|")
viab={}
for n,p in sizes:
    for sel in ('mag','grad'):
        R=[load(n,sel,s) for s in (101,102)]
        if not all(R): 
            if any(R): print(f"| {n} | {p} | {sel} | (incompleto) |")
            continue
        cells=[]
        for t in names: cells.append(" / ".join(f"{r[0][t]:.3f}" for r in R))
        ok=all(r[0][t]>=0.95 for r in R for t in names[:4]); viab[(n,sel)]=ok
        fz=",".join(f"{r[1]['olvido_medio']}/{r[1]['congelado_verificado']}" for r in R)
        print(f"| {n} | {p} | {sel} | "+" | ".join(cells)+f" | {fz} | {'SÍ' if ok else 'no'} |")
print("\n### P-2 Memoria [CALCULADO: 4·N + ceil(3·N/8) B] y tiempo de entrenamiento (suma de fases, s101 / s102)\n")
print("| Red | Params | Bytes | vs 4 redes mínimas (52 928 B) | Segundos |\n|---|---|---|---|---|")
for n,p in sizes:
    R=[load(n,'mag',s) for s in (101,102)]
    b=4*p+math.ceil(3*p/8)
    print(f"| {n} | {p} | {b} | {b/52928:.2f}× | "+(" / ".join(f"{r[2]:.0f}" for r in R) if all(R) else "—")+" |")
print("\n### P-3 Gradiente frente a magnitud: diferencia de precisión media de las 4 tareas resolubles (grad − mag)\n")
print("| Red | s101 | s102 |\n|---|---|---|")
for n,p in sizes[:3]:
    row=[]
    for s in (101,102):
        a,b=load(n,'grad',s),load(n,'mag',s)
        if a and b: row.append(f"{sum(a[0][t] for t in names[:4])/4-sum(b[0][t] for t in names[:4])/4:+.3f}")
        else: row.append("—")
    print(f"| {n} | {row[0]} | {row[1]} |")
