"""Lanza las corridas de la hipótesis 'pila congelada' con 2 trabajadores; salta las ya completas (existe resumen.csv)."""
import subprocess, os, sys, time
ROOT = os.path.dirname(os.path.abspath(__file__)); os.chdir(ROOT)
STEPS = 3000
CONFIGS = {
    'stack':        '--strategy stack',
    'plain6':       '--strategy plain',
    'plain2':       '--strategy plain --layers 2',
    'replay6':      '--strategy replay --replay-p 0.3',
    'ewc1000':      '--strategy ewc --ewc-lambda 1000',
    'plain6_heads': '--strategy plain --task-heads 1',
    'ewc100':       '--strategy ewc --ewc-lambda 100',
    'ewc10000':     '--strategy ewc --ewc-lambda 10000',
}
SEEDS = [101, 102, 103]
jobs = [(f'fsrun/{k}_s{s}', f'--seed {s} --steps {STEPS} --probe 100 {a}') for s in SEEDS for k, a in CONFIGS.items()]
def done(o): return os.path.exists(f'{o}/resumen.csv')
running = []
for o, a in jobs:
    if done(o): continue
    while len([p for p in running if p.poll() is None]) >= 2: time.sleep(5)
    os.makedirs(o, exist_ok=True)
    running.append(subprocess.Popen(f'./fs {a} --out {o} > {o}.log 2>&1', shell=True))
for p in running: p.wait()
