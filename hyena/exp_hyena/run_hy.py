import subprocess,sys,time,os
os.chdir('/tmp/claude-0/-home-claude/2ad1f131-18b7-5d06-88bb-377886fc6e77/scratchpad/hy/mt')
for s in [int(x) for x in sys.argv[1:]]:
    if os.path.exists(f'run/hy_{s}/eval.csv') and sum(1 for _ in open(f'run/hy_{s}/eval.csv'))>=26: continue
    t0=time.time()
    with open(f'run/log_hy_{s}.txt','w') as f:
        p=subprocess.Popen(['./mt_hy','--variant','hy','--seed',str(s),'--steps','6000','--batch','16','--out',f'run/hy_{s}'],stdout=f,stderr=subprocess.STDOUT)
        _,st,ru=os.wait4(p.pid,0)
    open(f'run/mem_hy_{s}.txt','w').write(f'{time.time()-t0:.0f} s total, maxrss_kb={ru.ru_maxrss}\n')
