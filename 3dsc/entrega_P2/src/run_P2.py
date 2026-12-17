import subprocess, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
cfgs={'S10':(16,4),'S15':(16,6),'S21':(32,3),'REF40':(32,6)}
jobs=[]
for name in ['S10','S15','S21']:
    for sel in ['mag','grad']:
        for s in (101,102): jobs.append((name,sel,s))
for s in (101,102): jobs.append(('REF40','mag',s))
run=[]
for name,sel,s in jobs:
    o=f'p2run/{name}_{sel}_s{s}'
    if os.path.exists(f'{o}/resumen.csv'): continue
    while len([p for p in run if p.poll() is None])>=2: time.sleep(5)
    os.makedirs(o,exist_ok=True); d,L=cfgs[name]
    run.append(subprocess.Popen(f'./p2/pn2 --strategy packnet --keep 0.3 --sel {sel} --perm 0,1,2,4,3 --d {d} --layers {L} --seed {s} --steps 3000 --probe 100 --out {o} > {o}.log 2>&1',shell=True))
for p in run: p.wait()
open('p2run/FIN','w').write('ok')
