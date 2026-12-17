import subprocess, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
run = []
for s in (101, 102, 103):
    o = f'fsrun/route30_s{s}'
    if os.path.exists(f'{o}/resumen.csv'): continue
    while len([p for p in run if p.poll() is None]) >= 2: time.sleep(5)
    os.makedirs(o, exist_ok=True)
    run.append(subprocess.Popen(f'./fs3 --strategy packnet --keep 0.3 --route 1 --seed {s} --steps 3000 --probe 100 --out {o} > {o}.log 2>&1', shell=True))
for p in run: p.wait()
