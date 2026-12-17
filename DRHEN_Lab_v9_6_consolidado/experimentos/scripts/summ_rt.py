import csv, glob, os, statistics as st, collections
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T = ['copy-48', 'copy-128', 'copia-inversa', 'asociacion', 'recuperacion']
R = ['oracle', 'A_seq', 'A_buf', 'B', 'aleatorio', 'A_buf_ruido', 'B_ruido']
dirs = sorted(d for d in glob.glob('fsrun/route30_s*/') if os.path.exists(d + 'routing_acc.csv') and os.path.exists(d + 'resumen.csv'))
ms = lambda x: f"{st.mean(x):.3f} ± {st.stdev(x) if len(x) > 1 else 0:.3f}"
acc = collections.defaultdict(list); ident = collections.defaultdict(list); conf = collections.defaultdict(float); cost = collections.defaultdict(list)
for d in dirs:
    rows = list(csv.DictReader(open(d + 'routing_acc.csv')))
    for r in rows:
        if r['fase'] == '5': acc[(r['router'], r['tarea_real'])].append(float(r['precision_simbolo'])); ident[(r['router'], r['tarea_real'])].append(float(r['identificacion']))
    for r in csv.DictReader(open(d + 'routing_conf.csv')):
        if r['fase'] == '5': conf[(r['router'], r['tarea_real'], r['mascara_elegida'])] += float(r['n'])
    for r in csv.DictReader(open(d + 'cost_matrix.csv')): cost[(r['tarea'], r['mascara'])].append(float(r['precision_simbolo']))
n = len(dirs)
out = [f'# Enrutamiento de máscaras sin indicar la tarea (packnet30, tras la fase 5, n={n} semillas)', '']
out += ['## Nivel 2: rendimiento del cerebro completo (precisión por símbolo, media ± sd entre semillas)', '', '| Router | ' + ' | '.join(T) + ' | Media 5 tareas | Identificación media |', '|---|' + '---|' * 7]
for r in R:
    per = [[st.mean(acc[(r, t)])] for t in T]
    seedmeans = [st.mean(acc[(r, t)][i] for t in T) for i in range(n)]
    idm = st.mean(st.mean(ident[(r, t)]) for t in T)
    out.append(f'| {r} | ' + ' | '.join(f'{st.mean(acc[(r, t)]):.3f}' for t in T) + f' | {ms(seedmeans)} | {idm:.3f} |')
out += ['', '## Nivel 1: matriz de confusión (filas = tarea real, columnas = máscara elegida; % sobre n semillas × 200 secuencias)', '']
for r in R:
    out += [f'**{r}**', '', '| Real \\ elegida | ' + ' | '.join(T) + ' |', '|---|' + '---|' * 5]
    for t in T:
        tot = sum(conf[(r, t, u)] for u in T) or 1
        out.append(f'| {t} | ' + ' | '.join(f'{100*conf[(r, t, u)]/tot:.1f}' for u in T) + ' |')
    out.append('')
out += ['## Coste de elegir mal: precisión de la tarea (fila) usando la máscara de otra tarea (columna), modelo final', '', '| Real \\ máscara | ' + ' | '.join(T) + ' |', '|---|' + '---|' * 5]
for t in T: out.append(f'| {t} | ' + ' | '.join(f'{st.mean(cost[(t, u)]):.3f}' for u in T) + ' |')
open('RESULTADOS_enrutadores.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
