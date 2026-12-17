import subprocess,os,sys,time,shlex
os.chdir('/tmp/claude-0/-home-claude/2ad1f131-18b7-5d06-88bb-377886fc6e77/scratchpad/hy/mt')
# jobs: (outdir, nfases, args)
def jobs():
    J=[]
    seeds=range(101,106)
    for lr in ('3e-3','1e-3','3e-4'):
        for s in seeds:
            J.append((f'expA/lr{lr}_s{s}',1,f'--tasks 3 --steps 12000 --lr {lr} --probe 100 --seed {s}','diagB_run'))
    # B/C: asociación sola, 12000 pasos, lr 3e-3
    base='--tasks 3 --steps 12000 --lr 3e-3 --probe 100'
    variants={
     'B1_mlp':'--mlp 2 --match 28548 --wf 32',
     'B0_2capas_sinmlp':'--match 28548 --layers 2 --fixlayers --wf 32',
     'C1_ffn64':'--wf 64',
     'C2_freq14':'--freq 14',
     'C3_sin_normalizar':'--wnorm 0',
     'C4_sin_wd_filtros':'--fwd 0'}
    for s in seeds:
        for k,v in variants.items():
            J.append((f'expBC/{k}_s{s}',1,f'{base} {v} --seed {s}','diagB_run'))
    # D: replay copy-48 -> inversa
    for s in seeds:
        for r in (0.0,0.1,0.2):
            J.append((f'expD/hy_r{int(r*100)}_s{s}',2,f'--tasks 0,2 --steps 6000 --probe 100 --replay {r} --seed {s}','diagB_run'))
            J.append((f'expD/ssm_r{int(r*100)}_s{s}',2,f'--model ssm --tasks 0,2 --steps 6000 --probe 100 --replay {r} --seed {s}','diagB_run'))
    return J
def done(o,n):
    l=o+'.log'
    return os.path.exists(l) and sum(1 for x in open(l) if x.startswith('fase '))>=n
def nrun():
    return int(subprocess.run("pgrep -fc '^./diag'",shell=True,capture_output=True,text=True).stdout.strip() or 0)
only=sys.argv[1] if len(sys.argv)>1 else ''
only=''
procs=[]
import re
def key(j):
    sd=int(re.search(r'_s(\d+)$',j[0]).group(1)); kind={'expD':0,'expBC':1,'expA':2}[j[0].split('/')[0]]
    return (sd>103, kind, sd)
for o,n,a,b in sorted(jobs(),key=key):
    if only and not o.startswith(only): continue
    if done(o,n): continue
    while nrun()>=2: time.sleep(10)
    procs.append(subprocess.Popen(f'./{b} {a} --out {o} > {o}.log 2>&1',shell=True))
    time.sleep(3)
for p in procs: p.wait()
