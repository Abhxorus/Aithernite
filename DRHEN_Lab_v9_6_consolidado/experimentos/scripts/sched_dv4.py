import subprocess, time
def nrun(): return int(subprocess.run("pgrep -fc '^./dv --strategy'",shell=True,capture_output=True,text=True).stdout.strip() or 0)
for s in (101,102,103):
    while nrun()>=2: time.sleep(15)
    subprocess.Popen(["./dv","--strategy","derive","--seed",str(s),"--steps","3000","--probe","100","--variants","grad:0","--out",f"dvrun/derive0_s{s}"],stdout=open(f"dvrun/derive0_s{s}.log","w"),stderr=subprocess.STDOUT); print("inicia",s,flush=True); time.sleep(5)
