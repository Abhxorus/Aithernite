import csv, glob, os, statistics as st, collections, sys
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
TASKS = ['copy-48', 'copy-128', 'copia-inversa', 'asociacion', 'recuperacion']
def ms(x): return f"{st.mean(x):.3f} ± {st.stdev(x) if len(x) > 1 else 0:.3f}"
runs = collections.defaultdict(list)
for d in sorted(glob.glob('fsrun/*_s*/')):
    d = d.rstrip('/'); cfg = os.path.basename(d).rsplit('_s', 1)[0]
    if os.path.exists(d + '/resumen.csv'): runs[cfg].append(d)
out = ['# Hipótesis "pila congelada" — resultados (Hyena, 5 tareas, 3000 pasos/fase)', '']
out += ['| Configuración | Semillas | Parámetros | Precisión final media (5 tareas) | Olvido medio (T1–T4) | Congelado verificado | Tiempo total (s) |', '|---|---|---|---|---|---|---|']
mats = {}
for cfg, ds in runs.items():
    fin, forg, par, ver, tim = [], [], None, set(), []
    mat = [[[] for _ in range(5)] for _ in range(5)]
    steps90 = [[] for _ in range(5)]
    for d in ds:
        r = list(csv.DictReader(open(d + '/resumen.csv')))[0]
        fin.append(float(r['precision_final_media'])); forg.append(float(r['olvido_medio'])); par = r['parametros']; ver.add(r['congelado_verificado'])
        rows = list(csv.DictReader(open(d + '/eval.csv')))
        secs = {}
        for x in rows:
            ph = int(x['fase']) - 1; t = TASKS.index(x['tarea_evaluada']); mat[ph][t].append(float(x['simbolo'])); secs[ph] = float(x['segundos_fase'])
        tim.append(sum(secs.values()))
        cur = collections.defaultdict(list)
        for x in csv.DictReader(open(d + '/curves.csv')): cur[int(x['fase']) - 1].append((int(x['paso']), float(x['simbolo_probe'])))
        for ph, pts in cur.items():
            hit = [s for s, a in pts if a >= 0.9]; steps90[ph].append(min(hit) if hit else None)
    mats[cfg] = (mat, steps90, len(ds))
    out.append(f"| {cfg} | {len(ds)} | {par} | {ms(fin)} | {ms(forg)} | {','.join(sorted(ver))} | {st.mean(tim):.0f} |")
out.append('')
for cfg, (mat, steps90, n) in mats.items():
    out += [f'## {cfg} (n={n})', '', 'Precisión por símbolo, media entre semillas (fila = tras la fase, columna = tarea evaluada)', '', '| Tras fase | ' + ' | '.join(TASKS) + ' |', '|---|' + '---|' * 5]
    for ph in range(5):
        if mat[ph][0]: out.append(f'| {ph+1} ({TASKS[ph]}) | ' + ' | '.join(f'{st.mean(mat[ph][t]):.3f}' for t in range(5)) + ' |')
    s = []
    for ph in range(5):
        v = steps90[ph]; ok = [x for x in v if x is not None]
        s.append(f"{TASKS[ph]}: {int(st.median(ok)) if ok else 'no llega'}" + (f" [{len(v)-len(ok)} sin llegar]" if len(ok) < len(v) else ''))
    out += ['', 'Pasos hasta 90 % (probe, rejilla 100, mediana): ' + '; '.join(s), '']
open('RESULTADOS_pila_congelada.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
