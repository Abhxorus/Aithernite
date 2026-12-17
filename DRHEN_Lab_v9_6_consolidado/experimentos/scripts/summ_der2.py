import csv,collections
S=[101,102]; M=['scratch','grad','rand','mag']
N={'scratch':'A. Desde cero (solo T2)','grad':'B. Derivación por gradiente','rand':'C. Derivación aleatoria','mag':'D. Derivación por magnitud'}
R={s:{r['metodo']:r for r in csv.DictReader(open(f'derrun2/s{s}/derivacion.csv'))} for s in S}
C=collections.defaultdict(dict)
for s in S:
    for r in csv.DictReader(open(f'derrun2/s{s}/curvas.csv')): C[(s,r['metodo'])][int(r['paso'])]=float(r['precision_T2_64'])
o=[];P=o.append
f=lambda x:float(x)
P("### T-1. Tabla comparativa por semilla (precisión por símbolo; 200 secuencias en la evaluación final)\n")
P("| semilla | método | T2 final | pasos a 50 % / 90 % / 99 % (sondas cada 100 pasos, 64 sec.) | Z1 en T1 | Z0 en T1 antes → después | exclusivos declarados / reales | compartidos con Z0 | entrenamiento (s) |\n|---|---|---|---|---|---|---|---|---|")
for s in S:
    for m in M:
        r=R[s][m]; ex=int(r['exclusivos_Z1_total']); 
        P(f"| {s} | {N[m]} | {f(r['Z1_T2']):.3f} | {r['paso50']} / {r['paso90']} / {r['paso99']} | {f(r['Z1_T1']):.3f} | {f(r['Z0_T1']):.3f} → {f(r['Z0_T1_despues']):.3f} | {r['exclusivos_declarados']} / {ex:,} | {int(r['compartidos_con_Z0']):,} | {f(r['seg_entrenamiento']):.0f} |")
P("\n(-1 = umbral no alcanzado en las sondas.)\n")
P("### T-2. Curva de aprendizaje en T2 (precisión en 64 secuencias fijas)\n")
steps=[100,200,300,500,800,1000,1500,2000,3000]
P("| semilla | método | "+" | ".join(f"{p}" for p in steps)+" |\n|---|---|"+"---|"*len(steps))
for s in S:
    for m in M: P(f"| {s} | {N[m]} | "+" | ".join(f"{C[(s,m)].get(p,float('nan')):.2f}" for p in steps)+" |")
P("\n### T-3. Memoria real y costes\n")
P("| semilla | método | bytes de Z0 | archivo de Z1 (bytes) | Z0 + Z1 almacenados | dos redes completas | ahorro frente a dos redes | reconstruir Z1 (µs) | cambiar Z0↔Z1 (µs) | inferencia 200 sec. T2 / Z0 en T1 (s) |\n|---|---|---|---|---|---|---|---|---|---|")
for s in S:
    for m in M:
        r=R[s][m]; z0=int(r['bytes_Z0']); b=int(r['bytes_archivo_delta']) if m!='scratch' else z0
        P(f"| {s} | {N[m]} | {z0:,} | {b:,} | {z0+b:,} | {2*z0:,} | {100*(1-(z0+b)/(2*z0)):.1f} % | {f(r['recon_us']):.1f} | {f(r['switch_us']):.1f} | {f(r['inferencia_T2_s_200seq']):.2f} / {f(r['inferencia_Z0_T1_s_200seq']):.2f} |")
P("\n### T-4. Integridad (1 = superada) y hashes\n")
P("| semilla | método | Z0 hash intacto | compartidos = Z0 bit a bit | Z0 reevaluada igual | Z1 reconstruida = efectiva bit a bit | guardar/cargar da mismos resultados | aislamiento | exclusivos reales = declarados | hash Z0 antes = después |\n|---|---|---|---|---|---|---|---|---|---|")
for s in S:
    for m in M:
        r=R[s][m]; ok=int(r['exclusivos_Z1_total'])==int(r['exclusivos_declarados']) if m!='scratch' else 'n/a'
        P(f"| {s} | {m} | {r['i1_hash_Z0']} | {r['i2_no_seleccionados_iguales'] if m!='scratch' else 'n/a'} | {r['i3_Z0_T1_tras']} | {r['i4_reconstruccion_bit_exacta']} | {r['i5_disco_igual_resultados']} | {r['i6_aislamiento']} | {int(ok) if ok!='n/a' else ok} | {int(r['hash_Z0_antes']==r['hash_Z0_despues'])} ({int(r['hash_Z0_antes']):x}) |")
open('RESULTADOS_A2_tablas.md','w').write('\n'.join(o)); print('\n'.join(o))
