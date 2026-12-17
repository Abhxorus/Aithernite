import subprocess, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
run=[]
for s in (101,102):
    o=f'p3run/S21_need_mag_s{s}'
    if os.path.exists(f'{o}/resumen.csv'): continue
    os.makedirs(o,exist_ok=True)
    run.append(subprocess.Popen(f'./p3/pn3 --strategy packnet --keep 0.3 --keeps 0.0923,0.1017,0.3525,0.5443 --sel mag --perm 0,1,2,4,3 --d 32 --layers 3 --seed {s} --steps 3000 --probe 100 --out {o} > {o}.log 2>&1',shell=True))
for p in run: p.wait()
open('p3run/FIN','w').write('ok')
