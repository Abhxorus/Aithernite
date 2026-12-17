import csv, glob, math, collections, sys
import numpy as np
rows=[]
for f in sorted(glob.glob('rb2run_it2/s10?/cells.csv')):
    rows+=list(csv.DictReader(open(f)))
TN=["copy-48","copy-128","copia-inversa","asociacion","recuperacion"]
def wil(k,n,z=1.96):
    if n==0: return (float('nan'),)*2
    p=k/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d; return (c-h,c+h)
def fmt(k,n):
    lo,hi=wil(k,n); return f"{100*k/n:5.1f}% [{100*lo:.0f},{100*hi:.0f}]" if n else "-"
C=collections.defaultdict(lambda: collections.defaultdict(float))
seeds=sorted({r['semilla'] for r in rows})
def key(r): return (r['router'],r['variante'],r['vista'],r['tarea'])
for r in rows:
    k=key(r); c=C[k]; c['n']+=int(r['n']); c['ans']+=int(r['respondidas'])
    for u in range(5): c[f'c{u}']+=int(r[f'c{u}'])
    for a in ('abst_novedad','abst_estab','abst_margen','abst_dist'): c[a]+=int(r[a])
    c['ok']+=float(r['ok_simbolos']); c['tot']+=float(r['total_simbolos'])
    ps=(r['semilla'],)+k; 
R3=["A_buffer","B_prototipos","D_interna"]
VARS=["solo_dist","dist+margen","dist+margen+nov","dist+margen+estab","completa","ninguna"]
out=[]
P=out.append
def agg(router,var,views,tasks):
    s=collections.defaultdict(float)
    for v in views:
        for t in tasks:
            c=C.get((router,var,v,t))
            if c:
                for kk,val in c.items(): s[kk]+=val
    return s
# --- 1. K ---
P("### T1. Entradas conocidas claras (vista orig; 5 tareas × 200 prompts × 3 semillas = 3000)\n")
P("| router | política | cobertura (acepta) | rechazo incorrecto | precisión de ruta (entre aceptadas) | cerebro completo (abst.=0) |\n|---|---|---|---|---|---|")
for R in R3:
    for var in ["ninguna","solo_dist","dist+margen","completa"]:
        s=agg(R,var,["orig"],TN); corr=sum(C[(R,var,'orig',t)][f'c{i}'] for i,t in enumerate(TN))
        P(f"| {R} | {var} | {fmt(s['ans'],s['n'])} | {fmt(s['n']-s['ans'],s['n'])} | {fmt(corr,s['ans'])} | {s['ok']/s['tot']:.3f} |")
o=agg("oraculo_tarea","ninguna",["orig"],TN); a=agg("aleatorio","ninguna",["orig"],TN)
P(f"| oráculo | - | 100% | 0% | 100% | {o['ok']/o['tot']:.3f} |\n| aleatorio | - | 100% | 0% | {fmt(sum(C[('aleatorio','ninguna','orig',t)][f'c{i}'] for i,t in enumerate(TN)),a['n'])} | {a['ok']/a['tot']:.3f} |\n")
# --- 2. NOVEDAD ---
UN=["unk_marcA_cal","unk_marcB","unk_ruido","unk_token","estr_copia28","estr_copia208","estr_assoc2","estr_assoc8"]
P("### T2. Novedad: aceptación de entradas desconocidas (menor es mejor; 600 por subtipo y router)\n")
P("| subtipo | "+" | ".join(f"{R} {v}" for R in R3 for v in ["solo_dist","dist+margen","completa"])+" |\n|---|"+"---|"*9)
for u in UN:
    cells=[]
    for R in R3:
        for v in ["solo_dist","dist+margen","completa"]:
            c=C[(R,v,u,"desconocida")]; cells.append(fmt(c['ans'],c['n']))
    P(f"| {u}{' (familia de calibración)' if u=='unk_marcA_cal' else ''} | "+" | ".join(cells)+" |")
P("\nControl de cobertura igualada (azar con la misma tasa de abstención que la política completa): en desconocidas acepta por construcción lo mismo que la política; el valor está en la columna 'precisión', no aquí.\n")
# --- 3. AMBIGÜEDAD ---
P("### T3. Ambigüedad real: copy-48 y copia-inversa con la información del marcador perdida (|A(x)|=2)\n")
P("Abstención correcta = el router no elige tarea. Elegir una de las dos acierta como mucho el 50 %.\n")
AM=["borrado","relleno","cero"]
P("| vista | router | solo_dist abst. | dist+margen abst. | completa abst. | completa: elige alguna de las 2 correctas | cerebro (abst.=0) completa |\n|---|---|---|---|---|---|---|")
for v in AM:
    for R in R3:
        cs=[]
        for var in ["solo_dist","dist+margen","completa"]:
            s=agg(R,var,[v],["copy-48","copia-inversa"]); cs.append(fmt(s['n']-s['ans'],s['n']))
        s=agg(R,"completa",[v],["copy-48","copia-inversa"])
        right=sum(C[(R,"completa",v,t)][f'c{i}'] for i,t in [(0,"copy-48"),(2,"copia-inversa")])
        P(f"| {v}{' (cal.)' if v=='cero' else ''} | {R} | "+" | ".join(cs)+f" | {fmt(right,s['n'])} | {s['ok']/s['tot']:.3f} |")
P("\nTareas con marcador perdido pero identificables por longitud/estructura (deben enrutarse, no abstenerse): precisión de ruta (entre aceptadas) y rechazo\n")
P("| vista | router (completa) | rechazo | ruta correcta entre aceptadas |\n|---|---|---|---|")
for v in AM:
    for R in R3:
        n=ans=corr=0
        for i,t in enumerate(TN):
            if t in ("copy-48","copia-inversa"): continue
            c=C[(R,"completa",v,t)]; n+=c['n']; ans+=c['ans']; corr+=c[f'c{i}']
        P(f"| {v} | {R} | {fmt(n-ans,n)} | {fmt(corr,ans)} |")
# --- ALIAS ---
P("\n### T4. Aliasing (vista neutra de copia-inversa = prompt válido de copy-48; NO es fallo del router)\n")
P("| router | elige copy-48 | elige copia-inversa | abstiene | cerebro (abst.=0, política ninguna) |\n|---|---|---|---|---|")
for R in R3:
    c=C[(R,"ninguna","neutra","copia-inversa")]; P(f"| {R} | {fmt(c['c0'],c['n'])} | {fmt(c['c2'],c['n'])} | {fmt(0,c['n'])} | {c['ok']/c['tot']:.3f} |")
P("\nAliasing estructural (prompts que SON válidos de otra tarea; no se puntúan como fallo):\n")
P("| banco | router (completa) | acepta | elige recuperacion | elige copia-inversa | elige copy-48 |\n|---|---|---|---|---|---|")
for u in ["alias_recall","alias_reverse"]:
    for R in R3:
        c=C[(R,"completa",u,"desconocida")]; P(f"| {u} | {R} | {fmt(c['ans'],c['n'])} | {fmt(c['c4'],c['n'])} | {fmt(c['c2'],c['n'])} | {fmt(c['c0'],c['n'])} |")
# --- DEG ---
P("\n### T5. Degradación (corrupción del router; el cerebro recibe la entrada original)\n")
dr=collections.defaultdict(list)
for f in sorted(glob.glob('rb2run_it2/s10?/deg_rule.csv')):
    for r in csv.DictReader(open(f)): dr[r['severidad']].append((r['tarea'],int(r['debe_abstenerse']),float(r['acc_limpia']),float(r['acc_corrupta'])))
P("Regla fijada de antemano (solo sustitución, validación): debe abstenerse si el cerebro-oráculo pierde más de la mitad de su precisión limpia.\n")
P("| severidad sust. | tareas/semillas que 'deben abstenerse' | precisión limpia→corrupta del cerebro (media) |\n|---|---|---|")
for s_ in ['10','20','40','60','80']:
    L=dr[s_]; P(f"| {s_}% | {sum(x[1] for x in L)}/{len(L)} | {np.mean([x[2] for x in L]):.2f}→{np.mean([x[3] for x in L]):.2f} |")
P("\n| vista | router | cobertura completa | precisión de ruta entre aceptadas | cerebro (abst.=0) completa | cerebro solo_dist | oráculo |\n|---|---|---|---|---|---|---|")
for v in ["sust10","sust20","sust40","sust60","sust80","trunc10","trunc30","trunc50","zero10","zero30","zero50"]:
    for R in R3:
        s=agg(R,"completa",[v],TN); corr=sum(C[(R,"completa",v,t)][f'c{i}'] for i,t in enumerate(TN)); s2=agg(R,"solo_dist",[v],TN); so=agg("oraculo_tarea","ninguna",[v],TN)
        P(f"| {v} | {R} | {fmt(s['ans'],s['n'])} | {fmt(corr,s['ans'])} | {s['ok']/s['tot']:.3f} | {s2['ok']/s2['tot']:.3f} | {so['ok']/so['tot']:.3f} |")
# --- ABLACION razones ---
P("\n### T6. Razón de abstención (política completa; 3 semillas)\n")
P("| banco | router | n | novedad | estabilidad | margen | distancia | acepta |\n|---|---|---|---|---|---|---|---|")
banks=[("orig",TN),("borrado",["copy-48","copia-inversa"]),("sust40",TN),("trunc30",TN)]
for name,tasks in banks:
    for R in R3:
        s=agg(R,"completa",[name],tasks); P(f"| {name} | {R} | {int(s['n'])} | {int(s['abst_novedad'])} | {int(s['abst_estab'])} | {int(s['abst_margen'])} | {int(s['abst_dist'])} | {int(s['ans'])} |")
for u in UN:
    for R in R3:
        c=C[(R,"completa",u,"desconocida")]; P(f"| {u} | {R} | {int(c['n'])} | {int(c['abst_novedad'])} | {int(c['abst_estab'])} | {int(c['abst_margen'])} | {int(c['abst_dist'])} | {int(c['ans'])} |")
# --- ablación de señales sobre bancos clave ---
P("\n### T7. Ablación de señales: abstención por política (K=orig: rechazo incorrecto; UNK reservadas: abstención; AMB reservada: abstención)\n")
P("| router | política | rechazo K | unk_marcB | unk_ruido | unk_token | copia28 | copia208 | assoc2 | assoc8 | AMB borrado |\n|---|---|---|---|---|---|---|---|---|---|")
for R in R3:
    for var in ["solo_dist","dist+margen","solo_novedad","solo_estab","dist+margen+nov","dist+margen+estab","completa"]:
        s=agg(R,var,["orig"],TN); cs=[fmt(s['n']-s['ans'],s['n'])]
        for u in ["unk_marcB","unk_ruido","unk_token","estr_copia28","estr_copia208","estr_assoc2","estr_assoc8"]:
            c=C[(R,var,u,"desconocida")]; cs.append(fmt(c['n']-c['ans'],c['n']))
        s=agg(R,var,["borrado"],["copy-48","copia-inversa"]); cs.append(fmt(s['n']-s['ans'],s['n']))
        P(f"| {R} | {var} | "+" | ".join(cs)+" |")
# control cobertura igualada: accuracy entre respondidas
P("\n### T8. Control de cobertura igualada frente a la política completa (precisión de ruta entre aceptadas, K orig y sust40)\n")
P("| banco | router | política completa | azar con misma cobertura |\n|---|---|---|---|")
for v in ["orig","sust40"]:
    for R in R3:
        s=agg(R,"completa",[v],TN); corr=sum(C[(R,"completa",v,t)][f'c{i}'] for i,t in enumerate(TN))
        s2=agg("aleatorio_cob_"+R,"completa",[v],TN); corr2=sum(C[("aleatorio_cob_"+R,"completa",v,t)][f'c{i}'] for i,t in enumerate(TN))
        P(f"| {v} | {R} | {fmt(corr,s['ans'])} | {fmt(corr2,s2['ans'])} |")
# --- umbrales/costes ---
P("\n### T9. Umbrales calibrados (validación), costes\n")
mrows=[]
for f in sorted(glob.glob('rb2run_it2/s10?/meta2.csv')): mrows+=list(csv.DictReader(open(f)))
P("| semilla | router | clave | valor |\n|---|---|---|---|")
for r in mrows: P(f"| {r['semilla']} | {r['router']} | {r['clave']} | {float(r['valor']):.4g} |")
open('RESULTADOS_abstencion_it2_tablas.md','w').write('\n'.join(out))
print('\n'.join(out))
