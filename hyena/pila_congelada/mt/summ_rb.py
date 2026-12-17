import csv, glob, os, statistics as st, collections
os.chdir(os.path.dirname(os.path.abspath(__file__)))
T = ['copy-48', 'copy-128', 'copia-inversa', 'asociacion', 'recuperacion']
U = ['desc_nuevo', 'desc_ruido']
R = ['oraculo', 'A_buffer', 'B_prototipos', 'D_interna', 'aleatorio', 'B_aug']
VW = ['orig', 'neutral', 'sin_marcador', 'corrupta20', 'corrupta40', 'corrupta60']
AMB = {'neutral': {'copy-48', 'copia-inversa'}, 'sin_marcador': {'copy-48', 'copia-inversa'}}
dirs = sorted(glob.glob('rbrun/s*/'))
ms = lambda x: f"{st.mean(x):.3f}" + (f" ± {st.stdev(x):.3f}" if len(x) > 1 else '')
conf = collections.defaultdict(lambda: collections.defaultdict(float))   # seed -> (router,view,task,choice)
acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0, 0]))
meta = collections.defaultdict(list); abl = collections.defaultdict(list); cost = collections.defaultdict(list)
for d in dirs:
    s = d.rstrip('/').split('/')[-1]
    for r in csv.DictReader(open(d + 'bench_conf.csv')): conf[s][(r['router'], r['vista'], r['tarea'], r['eleccion'])] += float(r['n'])
    for r in csv.DictReader(open(d + 'bench_acc.csv')):
        a = acc[s][(r['router'], r['vista'])]; a[0] += int(r['n']); a[1] += int(r['respondidas']); a[2] += float(r['ok_simbolos']); a[3] += float(r['total_simbolos'])
    for r in csv.DictReader(open(d + 'meta.csv')): meta[r['clave']].append(float(r['valor']))
    for r in csv.DictReader(open(d + 'ablacion.csv')): abl[(r['tarea'], r['pesos_de'])].append((float(r['precision_completa']), float(r['precision_sin_k']), float(r['precision_control_aleatorio']), float(r['pesos_ablacionados'])))
    for r in csv.DictReader(open(d + 'cost_matrix.csv')): cost[(r['tarea'], r['mascara'])].append(float(r['precision_simbolo']))
seeds = sorted(conf)
def frac(s, r, v, tasks, choice_fn):
    num = den = 0.0
    for t in tasks:
        for c in T + ['abstiene']:
            n = conf[s].get((r, v, t, c), 0); den += n
            if choice_fn(t, c): num += n
    return num / den if den else float('nan')
out = [f'# Banco de enrutamiento difícil — PackNet30 sin reentrenar, n={len(seeds)} semillas (media ± sd)', '',
       'Condiciones: el cerebro siempre recibe la entrada original; el enrutador recibe una *vista* (orig / marcadores neutralizados / sin marcadores / corrupta 20-40-60 %). Umbrales de rechazo calibrados en validación solo con tareas conocidas (1 % de falsa abstención). Abstención cuenta como 0 en el rendimiento del cerebro completo.', '']
for v in VW:
    amb = AMB.get(v, set()); clear = [t for t in T if t not in amb]
    out += [f'## Vista: {v}', '', '| Router | Identificación (tareas distinguibles) | Falsa abstención | Máscara equivocada | ' + ('Ambiguas: abstención correcta | Ambiguas: máscara equivocada | ' if amb else '') + 'Desconocida nueva: rechazo | Desconocida ruido: rechazo | Cerebro completo (5 tareas) | Cobertura |', '|---|---|---|---|' + ('---|---|' if amb else '') + '---|---|---|---|']
    for r in R:
        ident = [frac(s, r, v, clear, lambda t, c: c == t) for s in seeds]
        fabs = [frac(s, r, v, clear, lambda t, c: c == 'abstiene') for s in seeds]
        wrong = [frac(s, r, v, clear, lambda t, c: c != t and c != 'abstiene') for s in seeds]
        row = f'| {r} | {ms(ident)} | {ms(fabs)} | {ms(wrong)} | '
        if amb:
            row += f"{ms([frac(s, r, v, sorted(amb), lambda t, c: c == 'abstiene') for s in seeds])} | {ms([frac(s, r, v, sorted(amb), lambda t, c: c != 'abstiene' and c != t) for s in seeds])} | "
        if r == 'oraculo': row += 'n/a | n/a | '
        else:
            for u in U: row += ms([frac(s, r, v, [u], lambda t, c: c == 'abstiene') for s in seeds]) + ' | '
        full = [acc[s][(r, v)][2] / acc[s][(r, v)][3] for s in seeds]; cov = [acc[s][(r, v)][1] / acc[s][(r, v)][0] for s in seeds]
        out.append(row + f'{ms(full)} | {ms(cov)} |')
    out.append('')
out += ['## Coste de elegir mal la máscara (precisión de la tarea en fila con la máscara de la columna, sin enrutador)', '', '| Real \\ máscara | ' + ' | '.join(T) + ' |', '|---|' + '---|' * 5]
for t in T: out.append(f'| {t} | ' + ' | '.join(f'{st.mean(cost[(t, u)]):.3f}' for u in T) + ' |')
out += ['', '## Uso compartido de pesos protegidos (ablación)', '', 'Se anulan los pesos propiedad de la tarea k dentro de la máscara de la tarea t>k, y se compara con anular el mismo número de pesos al azar de esa máscara.', '',
        '| Tarea evaluada | Pesos de | n pesos | Precisión completa | Sin pesos de k | Control aleatorio | Caída (k) | Caída (control) |', '|---|---|---|---|---|---|---|---|']
for (t, k), L in abl.items():
    f, a, c, n = [st.mean(x[i] for x in L) for i in range(4)]
    out.append(f'| {t} | {k} | {n:.0f} | {f:.3f} | {a:.3f} | {c:.3f} | {f-a:+.3f} | {f-c:+.3f} |')
out += ['', '## Memoria y coste', '', '| Concepto | Valor |', '|---|---|']
for k, lab in [('mem_A_bytes', 'A: MLP + buffer (5 tareas, bytes)'), ('mem_A_por_tarea_bytes', 'A: buffer por tarea (bytes)'), ('mem_B_por_tarea_bytes', 'B: por tarea (bytes)'), ('mem_D_por_tarea_bytes', 'D: por tarea (bytes)'),
               ('mem_D_estandarizacion_bytes', 'D: estandarización (bytes, una vez)'), ('latencia_A_us_por_prompt', 'A/B: extracción de características (µs/prompt)'), ('latencia_D_us_por_prompt', 'D: pasada del cerebro con máscara 0 + características (µs/prompt)'),
               ('latencia_cerebro_us_por_secuencia', 'Referencia: pasada completa del cerebro, máscara 5 (µs/secuencia)')]:
    out.append(f'| {lab} | {st.mean(meta[k]):.1f} |')
out += ['', '(Latencias medidas en CPU compartida con otras corridas; solo sirven como orden de magnitud.)']
open('RESULTADOS_banco_enrutamiento.md', 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
