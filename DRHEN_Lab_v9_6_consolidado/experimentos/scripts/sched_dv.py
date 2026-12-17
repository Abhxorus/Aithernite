import subprocess, os, time, sys
jobs=[]
for s in (101,102,103):
    jobs.append((f"derive_s{s}", ["./dv","--strategy","derive","--seed",str(s),"--steps","3000","--probe","100","--out",f"dvrun/derive_s{s}"]))
    jobs.append((f"plain_s{s}", ["./dv","--strategy","plain","--task-heads","1","--phases","2","--seed",str(s),"--steps","3000","--probe","100","--out",f"dvrun/plain_s{s}"]))
    jobs.append((f"packnet_s{s}", ["./dv","--strategy","packnet","--phases","2","--seed",str(s),"--steps","3000","--probe","100","--out",f"dvrun/packnet_s{s}"]))
def done(n):
    d=f"dvrun/{n}"
    return os.path.exists(d+"/derive.csv") and "RESUMEN" in open(d+".log").read() if n.startswith("derive") else os.path.exists(d+"/resumen.csv")
running=[]
pending=[j for j in jobs if not done(j[0])]
while pending or running:
    running=[(n,p) for n,p in running if p.poll() is None]
    while pending and len(running)<2:
        n,c=pending.pop(0); os.makedirs("dvrun",exist_ok=True)
        running.append((n,subprocess.Popen(c,stdout=open(f"dvrun/{n}.log","w"),stderr=subprocess.STDOUT)))
        print("inicia",n,flush=True)
    time.sleep(5)
print("fin",flush=True)
