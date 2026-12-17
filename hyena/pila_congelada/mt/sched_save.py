import subprocess, os, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
run = []
for s in (101, 102, 103):
    o = f'fsrun/pn30save_s{s}'
    if os.path.exists(f'models/s{s}/params.bin'): continue
    while len([p for p in run if p.poll() is None]) >= 2: time.sleep(5)
    os.makedirs(o, exist_ok=True)
    run.append(subprocess.Popen(f'./fs4 --strategy packnet --keep 0.3 --seed {s} --steps 3000 --probe 0 --save models/s{s} --out {o} > {o}.log 2>&1', shell=True))
for p in run: p.wait()
