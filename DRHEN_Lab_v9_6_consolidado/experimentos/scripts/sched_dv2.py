import subprocess, os, time
jobs=[]
for s in (102,103):
    jobs.append((f"plain_s{s}", ["./dv","--strategy","plain","--task-heads","1","--phases","2","--seed",str(s),"--steps","3000","--probe","100","--out",f"dvrun/plain_s{s}"]))
    jobs.append((f"packnet_s{s}", ["./dv","--strategy","packnet","--phases","2","--seed",str(s),"--steps","3000","--probe","100","--out",f"dvrun/packnet_s{s}"]))
    jobs.append((f"derive_s{s}", ["./dv","--strategy","derive","--seed",str(s),"--steps","3000","--probe","100","--variants","grad:7320,rand:7320,mag:7320","--out",f"dvrun/derive_s{s}"]))
def nrun(): return int(subprocess.run("pgrep -fc '^./dv --strategy'",shell=True,capture_output=True,text=True).stdout.strip() or 0)
pending=list(jobs); procs=[]
while pending or any(p.poll() is None for p in procs):
    while pending and nrun()<2:
        n,c=pending.pop(0); procs.append(subprocess.Popen(c,stdout=open(f"dvrun/{n}.log","w"),stderr=subprocess.STDOUT)); print("inicia",n,flush=True); time.sleep(3)
    time.sleep(10)
print("fin",flush=True)
