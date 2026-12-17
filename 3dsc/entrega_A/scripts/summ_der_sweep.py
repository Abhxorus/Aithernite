import csv,collections
o=[];P=o.append
P("### A-6. Barrido de presupuesto (semillas 101 y 102; mismo protocolo; K = pesos de la matriz que pueden cambiar, además de la cabeza propia de 544 parámetros)\n")
P("| semilla | variante | K | Z1 en T2 | Z1 en T1 | exclusivos de Z1 | bytes exclusivos (idx+valor) |\n|---|---|---|---|---|---|---|")
rows=[]
for s in (101,102):
    for src in ('derrun','dersweep'):
        for r in csv.DictReader(open(f'{src}/s{s}/derivacion.csv')):
            m=r['metodo']
            if m.split('@')[0] in ('cabeza','grad','rand','mag','anti') : rows.append((s,m,r))
def kk(m,r): return int(r['K_seleccionados'])
for s in (101,102):
    for m,r in sorted([(m,r) for (ss,m,r) in rows if ss==s], key=lambda x:(x[0].split('@')[0],kk(*x))):
        P(f"| {s} | {m.split('@')[0]} | {r['K_seleccionados']} | {float(r['Z1_T2']):.3f} | {float(r['Z1_T1']):.3f} | {int(r['exclusivos_Z1_total']):,} | {int(r['bytes_Z1_exclusivos']):,} |")
open('RESULTADOS_A_barrido.md','w').write('\n'.join(o)); print('\n'.join(o))
