import subprocess, time
def nrun(): return int(subprocess.run("pgrep -fc '^./dv --strategy'",shell=True,capture_output=True,text=True).stdout.strip() or 0)
time.sleep(30)
for s in (102,103):
    while nrun()>=2 or subprocess.run("pgrep -f sched_dv4.py",shell=True,capture_output=True).stdout.strip(): time.sleep(15)
    subprocess.Popen(["./dv","--strategy","derive","--seed",str(s),"--steps","3000","--probe","100","--variants","grad:200,rand:200","--out",f"dvrun/derivebajo_s{s}"],stdout=open(f"dvrun/derivebajo_s{s}.log","w"),stderr=subprocess.STDOUT); print("inicia",s,flush=True); time.sleep(5)
