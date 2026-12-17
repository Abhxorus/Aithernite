import subprocess, os, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
S = 3000
C = {'stack_copy': '--strategy stack --copy-init 1', 'packnet30': '--strategy packnet --keep 0.3', 'packnet50': '--strategy packnet --keep 0.5'}
jobs = [(f'fsrun/{k}_s{s}', f'--seed {s} --steps {S} --probe 100 {a}') for s in (101, 102, 103) for k, a in C.items() if not (k == 'packnet50' and s != 101)]
run = []
for o, a in jobs:
    if os.path.exists(f'{o}/resumen.csv'): continue
    while len([p for p in run if p.poll() is None]) >= 2: time.sleep(5)
    os.makedirs(o, exist_ok=True)
    run.append(subprocess.Popen(f'./fs2 {a} --out {o} > {o}.log 2>&1', shell=True))
for p in run: p.wait()
