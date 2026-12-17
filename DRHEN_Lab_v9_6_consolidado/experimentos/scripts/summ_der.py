import csv,glob,statistics as st,collections
seeds=[101,102]
def old(run,seed):
    rows=list(csv.DictReader(open(f'fsrun/{run}_s{seed}/eval.csv')))
    g=lambda ph,t:[float(r['simbolo']) for r in rows if int(r['fase'])==ph and r['tarea_evaluada']==t][0]
    secs=[float(r['segundos_fase']) for r in rows if int(r['fase'])==2][0]
    tr=[int(r['parametros_entrenables']) for r in rows if int(r['fase'])==2][0]
    return dict(t1_fase1=g(1,'copy-48'),t1=g(2,'copy-48'),t2=g(2,'copy-128'),secs=secs,train=tr)
D=collections.defaultdict(dict)
for s in seeds:
    for r in csv.DictReader(open(f'derrun/s{s}/derivacion.csv')): D[s][r['metodo']]=r
o=[];P=o.append
P("### A-1. Resultados por semilla (precisión por símbolo, 200 secuencias por evaluación)\n")
P("| semilla | método | T1 tras aprender T2 | T2 | parámetros que pueden cambiar en T2 | parámetros exclusivos de la 2.ª configuración | tiempo de entrenamiento T2 (s) |\n|---|---|---|---|---|---|---|")
for s in seeds:
    z=next(iter(D[s].values()))
    P(f"| {s} | Z0 (solo T1) | {float(z['Z0_T1']):.3f} | {float(z['Z0_T2_cabeza0']):.3f} (cabeza 0) | – | – | – |")
    for run,name in [('plain6_heads','M1 entrenamiento convencional (cabezas por tarea)'),('plain6','M1b convencional (cabeza única)'),('packnet30','M2 PackNet30')]:
        d=old(run,s); ex={'plain6_heads':'39 808 (todos)','plain6':'37 632 (todos)','packnet30':'7 320 pesos + cabeza'}[run]
        P(f"| {s} | {name} (datos previos) | {d['t1']:.3f} | {d['t2']:.3f} | {d['train']:,} | {ex} | {d['secs']:.0f} |")
    for m in ['cabeza','grad','mag','rand','anti','full']:
        if m in D[s]:
            r=D[s][m]; P(f"| {s} | M3 derivación 3DSC: {m} | {float(r['Z1_T1']):.3f} | {float(r['Z1_T2']):.3f} | K={r['K_seleccionados']} | {int(r['exclusivos_Z1_total']):,} | {float(r['seg_entrenamiento']):.0f} |")
P("\n### A-2. Parámetros: modificados, compartidos y solape con PackNet30\n")
P("| semilla | variante | K permitidos | realmente modificados | permitidos sin cambio | exclusivos de Z1 (difieren de Z0, incl. cabeza) | compartidos con Z0 | solape con los pesos de la tarea 2 de PackNet30 |\n|---|---|---|---|---|---|---|---|")
for s in seeds:
    for m,r in D[s].items(): P(f"| {s} | {m} | {r['K_seleccionados']} | {r['modificados']} | {r['sin_cambio_entre_seleccionados']} | {int(r['exclusivos_Z1_total']):,} | {int(r['compartidos_con_Z0']):,} | {'–' if float(r['solape_con_packnet_T2'])<0 else format(float(r['solape_con_packnet_T2']),'.3f')} |")
P("\n### A-3. Costes\n")
P("| semilla | variante | RAM/disco Z0 (B) | bytes exclusivos de Z1 (idx+valor) | copia completa (B) | reconstruir Z1 desde Z0 (µs) | cambiar Z0↔Z1 (µs) |\n|---|---|---|---|---|---|---|")
for s in seeds:
    for m,r in D[s].items(): P(f"| {s} | {m} | {int(r['bytes_Z0']):,} | {int(r['bytes_Z1_exclusivos']):,} | {int(r['bytes_copia_completa']):,} | {float(r['recon_us']):.1f} | {float(r['switch_us']):.1f} |")
P("\n### A-4. Pruebas de integridad (1 = superada)\n")
P("| semilla | variante | hash de Z0 intacto | parámetros no permitidos = Z0 (bit a bit) | Z0 reevaluada igual tras entrenar Z1 | Z1 reconstruida desde disco bit a bit | resultados iguales tras recargar | aislamiento (sin referencias compartidas) |\n|---|---|---|---|---|---|---|---|")
for s in seeds:
    for m,r in D[s].items(): P(f"| {s} | {m} | {r['i1_hash_Z0']} | {r['i2_no_seleccionados_iguales']} | {r['i3_Z0_T1_tras']} | {r['i4_reconstruccion_bit_exacta']} | {r['i5_disco_igual_resultados']} | {r['i6_aislamiento']} |")
P("\n### A-5. Distribución por capa de los pesos permitidos (seleccionados / prunables de la capa)\n")
L=collections.defaultdict(lambda: collections.defaultdict(dict))
for s in seeds:
    for r in csv.DictReader(open(f'derrun/s{s}/capas.csv')): L[(s,r['metodo'])][int(r['capa'])]=(int(r['seleccionados']),int(r['prunables_en_capa']))
P("| semilla | variante | "+" | ".join(f"capa {l}" for l in range(6))+" |\n|---|---|"+"---|"*6)
for (s,m),dd in sorted(L.items()):
    if m in('cabeza','full'): continue
    P(f"| {s} | {m} | "+" | ".join(f"{dd[l][0]}/{dd[l][1]}" for l in range(6))+" |")
open('RESULTADOS_A_tablas.md','w').write('\n'.join(o)); print('\n'.join(o))
