import csv,glob,collections,statistics as st
def load(n): 
    r=[]
    for f in sorted(glob.glob(f'mdrun/s10?/{n}')): r+=list(csv.DictReader(open(f)))
    return r
o=[]; P=o.append
res=load('memdim_resultados.csv')
P("### M1-1. Reconstrucción y exactitud (cerebro real, 3 semillas × 5 tareas)\n")
P("| disposición | configuraciones bit-exactas | precisión = referencia (15 pares) | reconstrucción desde cero, mediana de medianas (µs) |\n|---|---|---|---|")
for d in ["A_packnet","B_completas","C_diferencial","D_dispersa_ref"]:
    L=[r for r in res if r['disposicion']==d]
    P(f"| {d} | {sum(int(r['exacta_bit']) for r in L)}/{len(L)} | {sum(abs(float(r['precision'])-float(r['precision_referencia']))<1e-12 for r in L)}/{len(L)} | {st.median(float(r['reconstruccion_us_mediana']) for r in L):.1f} |")
tk=collections.defaultdict(list)
for r in res:
    if r['disposicion']=='A_packnet': tk[r['tarea']].append(float(r['precision']))
P("\nPrecisión por tarea (idéntica en las 4 disposiciones): "+"; ".join(f"{k} {st.mean(v):.3f}" for k,v in tk.items())+f"; media {st.mean(sum(tk.values(),[])):.3f}\n")
P("### M1-2. Memoria (bytes, por semilla; idéntica en las 3)\n")
mem=load('memoria.csv'); P("| disposición | RAM de la estructura | disco (archivos escritos) | relativo a B |\n|---|---|---|---|")
base=[float(r['ram_bytes']) for r in mem if r['disposicion']=='B_completas'][0]
seen=set()
for r in mem:
    if r['disposicion'] in seen: continue
    seen.add(r['disposicion']); P(f"| {r['disposicion']} | {int(float(r['ram_bytes'])):,} | {int(float(r['disco_bytes'])):,} | {float(r['ram_bytes'])/base:.2f}× |")
P("\n### M1-3. SWITCH entre configuraciones (2000 cambios aleatorios; tiempo medio por cambio, elementos escritos)\n")
sw=load('switch.csv'); P("| disposición | tiempo medio (µs), 3 semillas | rango | elementos escritos por cambio |\n|---|---|---|---|")
for d in ["A_packnet","B_completas","C_diferencial","D_dispersa_ref"]:
    L=[r for r in sw if r['disposicion']==d]; t=[float(r['tiempo_medio_us']) for r in L]
    P(f"| {d} | {st.mean(t):.1f} | {min(t):.1f}–{max(t):.1f} | {st.mean(float(r['elementos_escritos_medios']) for r in L):.0f} |")
P("\n### M1-4. Capacidad tras cada tarea (semilla 101; idéntica en las 3)\n")
cp=[r for r in load('capacidad.csv') if r['semilla']=='101']
P("| tras la tarea | parámetros propios | acumulados podables | podables sin asignar | siempre activos |\n|---|---|---|---|---|")
for r in cp: P(f"| {r['tras_tarea']} | {r['parametros_propios']} | {r['acumulados_podables']} | {r['podables_sin_asignar']} | {r['siempre_activos']} |")
P("\n### M1-5. Fallo: ruido relativo del 5 % en los pesos de un solo grupo, evaluando las 5 configuraciones (precisión; 3 semillas)\n")
fo=load('fallo_compartido.csv'); T=["copy-48","copy-128","copia-inversa","asociacion","recuperacion"]
P("| ruido en pesos de | nº de configuraciones que lo leen | "+" | ".join(T)+" |\n|---|---|"+"---|"*5)
groups=[]; 
for r in fo:
    if r['ruido_en_pesos_de'] not in groups: groups.append(r['ruido_en_pesos_de'])
for g in groups:
    L=[r for r in fo if r['ruido_en_pesos_de']==g]; k=L[0]['participan_configs']
    P(f"| {g} | {k} | "+" | ".join(f"{st.mean(float(r['precision']) for r in L if r['tarea_evaluada']==t):.3f}" for t in T)+" |")
open('RESULTADOS_M1_tablas.md','w').write('\n'.join(o)); print('\n'.join(o))
