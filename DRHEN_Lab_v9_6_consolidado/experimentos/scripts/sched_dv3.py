import subprocess, os, time
def nrun(): return int(subprocess.run("pgrep -fc '^./dv --strategy'",shell=True,capture_output=True,text=True).stdout.strip() or 0)
while nrun()>=2 or os.system("pgrep -f sched_dv2.py >/dev/null")==0 and not os.path.exists("dvrun/derive_s103.log"): time.sleep(20)
c=["./dv","--strategy","derive","--seed","101","--steps","3000","--probe","100","--variants","grad:200,rand:200","--out","dvrun/derivebajo_s101"]
subprocess.Popen(c,stdout=open("dvrun/derivebajo_s101.log","w"),stderr=subprocess.STDOUT); print("inicia derivebajo",flush=True)
