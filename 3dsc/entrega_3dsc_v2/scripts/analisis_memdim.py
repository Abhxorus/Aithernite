"""Analisis numerico de la formulacion (NO es un experimento de la nueva arquitectura).
Usa pesos PackNet30 ya guardados (models/s101..s103) solo para contabilidad de almacenamiento y
reconstruccion exacta. Nada se entrena aqui."""
import numpy as np, time, math, json, sys
np.set_printoptions(precision=3, suppress=True)
out=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s); out.append(s)

# ---------- 1. Ejemplo pequeño: 2 capas, 3 configuraciones ----------
P("=== EJEMPLO 1: dos capas 2x2, tres configuraciones ===")
# Pool compartido de parametros por capa (indice plano i*2+j) y etiqueta de propietario
Theta={1:np.array([[ 0.8,-0.5],[ 0.3, 0.9]]), 2:np.array([[ 1.0, 0.4],[-0.7, 0.6]])}
# configuracion z -> por capa: mascara de referencias R (conexion (i,j) usada) + overrides
R={ (1,0):np.array([[1,1],[0,1]],bool), (1,1):np.array([[1,1],[1,1]],bool), (1,2):np.array([[1,0],[0,1]],bool),
    (2,0):np.array([[1,1],[1,0]],bool), (2,1):np.array([[1,1],[1,0]],bool), (2,2):np.array([[1,1],[1,1]],bool)}
ov={(2,2):{(1,0):-0.2}}   # config 2 sobreescribe W2[1,0] sin tocar el pool (copy-on-write)
def W(l,z):
    w=np.where(R[(l,z)],Theta[l],0.0).copy()
    for (i,j),v in ov.get((l,z),{}).items(): w[i,j]=v
    return w
x=np.array([1.0,2.0])
for z in range(3):
    h=np.tanh(x@W(1,z)); y=h@W(2,z)
    P(f"z={z}: W1=\n{W(1,z)}\n  W2=\n{W(2,z)}\n  h={h}, y={y}")
# Tensor denso M[l,z,i,j]
M=np.zeros((2,3,2,2))
for l in (1,2):
    for z in range(3): M[l-1,z]=W(l,z)
P("Tensor denso M[l,z,i,j]: forma",M.shape,"->",M.size,"valores =",M.size*4,"bytes (float32)")
# Esparso con referencias: pool 8 valores + mascaras 24 bits + 1 override
pool=Theta[1].size+Theta[2].size
bits_masks=sum(R[k].size for k in R)
P(f"Esparso con referencias: pool={pool} valores ({pool*4} B) + mascaras {bits_masks} bits ({math.ceil(bits_masks/8)} B) + 1 override (idx 1 B + val 4 B)")
P("Conexiones por conjunto (config usa): ",{k:int(R[k].sum()) for k in R})
# Reutilizacion: conexion (l=1,i=0,j=1) y (l=2,i=0,j=1)
for l in (1,2):
    P(f"conexion (l={l},0,1) referenciada por configs",[z for z in range(3) if R[(l,z)][0,1]])

# ---------- 2. Conexion reutilizada: interferencia ----------
P("\n=== EJEMPLO 2: conexion reutilizada por varias configuraciones ===")
y0_before=[ (np.tanh(x@W(1,z))@W(2,z)) for z in range(3)]
# Escritura NAIVE in-place en el pool (conexion W1[0,1]=-0.5 compartida por z=0,z=1) para aprender z=1
Theta_save=Theta[1].copy(); Theta[1][0,1]=+0.9   # actualizacion que mejora z=1 pero esta en el pool
y_after=[ (np.tanh(x@W(1,z))@W(2,z)) for z in range(3)]
P("salidas antes  (z0,z1,z2):",np.round(y0_before,4))
P("salidas despues(z0,z1,z2):",np.round(y_after,4),"<- z0 cambia aunque 'no se entreno': interferencia")
Theta[1]=Theta_save
# copy-on-write: z=1 recibe override propio, z=0 intacto
ov[(1,1)]={(0,1):0.9}
y_cow=[ (np.tanh(x@W(1,z))@W(2,z)) for z in range(3)]
P("salidas con copy-on-write:",np.round(y_cow,4),"(z0 y z2 identicas a 'antes'; coste: 1 override = 5 B)")
del ov[(1,1)]

# ---------- 3. Reconstruccion diferencial ----------
P("\n=== EJEMPLO 3: reconstruccion desde diferencias ===")
base=np.array([0.80,-0.50,0.30,0.90],dtype=np.float32)
c1=base.copy(); c1[1]=-0.45; c1[3]=1.10      # derivada de base: cambia 2
c2=c1.copy(); c2[0]=0.85                       # derivada de c1: cambia 1
patch1={1:c1[1],3:c1[3]}; patch2={0:c2[0]}
def apply(b,p):
    r=b.copy()
    for k,v in p.items(): r[k]=v
    return r
P("base",base,"c1",c1,"c2",c2)
P("reconstruir c2 = patch2(patch1(base)):",apply(apply(base,patch1),patch2),
  "bit-exacto:",np.array_equal(apply(apply(base,patch1),patch2),c2))
P("almacenamiento: completo 3x4x4=48 B; diferencial 16 + (2+1 parches)*(1 B idx+4 B val)=31 B (en este tamano el indice pesa)")
# Delta aditivo en float32: no siempre exacto
rng=np.random.default_rng(0)
a=rng.normal(size=1_000_000).astype(np.float32); b=rng.normal(size=1_000_000).astype(np.float32)
d=(b-a).astype(np.float32); rec=(a+d).astype(np.float32)
P(f"delta aditivo float32: fraccion reconstruida no bit-exacta = {np.mean(rec!=b):.4f}; error max = {np.max(np.abs(rec-b)):.2e}")
P("  (semantica de parche/sobrescritura: 0 de error por construccion)")

# ---------- 4. Contabilidad sobre PackNet30 real ----------
P("\n=== CONTABILIDAD sobre pesos PackNet30 guardados (analisis; no entrena) ===")
rows=[]
for s in (101,102,103):
    try:
        p=np.fromfile(f'../mt/models/s{s}/params.bin',dtype=np.float32)
        al=np.fromfile(f'../mt/models/s{s}/alloc.bin',dtype=np.int32)
    except Exception as e:
        P(f"s{s}: no disponible ({e})"); continue
    n=p.size; T=5
    def cfg(t): return np.where((al<0)|(al<=t),p,np.float32(0))   # config de la tarea t: siempre activos (-1) + propiedad<=t
    full=[cfg(t) for t in range(T)]
    B_full=T*n*4
    # esparso: pool + etiquetas de propietario (6 estados -> 3 bits)
    B_sparse=n*4+math.ceil(n*3/8)
    # diferencial por parche: base=config 0 densa + parches con indices (4 B) y valores (4 B)
    owned=[(al==t) for t in range(T)]; always=(al<0)
    B_diff=(int(always.sum())+sum(int(owned[t].sum()) for t in range(T)))*8   # base dispersa (siempre activos + tarea 0) + parches (indice+valor)
    # diferencial con base densa
    B_diff_dense_base=n*4+sum(int(owned[t].sum())*8 for t in range(1,T))
    # reconstruccion bit-exacta
    ok_sparse=all(np.array_equal(np.where((al<0)|(al<=t),p,np.float32(0)),full[t]) for t in range(T))
    rec=np.where(always|owned[0],p,np.float32(0)); ok_diff=np.array_equal(rec,full[0])
    for t in range(1,T):
        idx=np.flatnonzero(owned[t]); vals=p[idx]
        rec=rec.copy(); rec[idx]=vals; ok_diff&=np.array_equal(rec,full[t])
    # reutilizacion: en cuantas configuraciones participa cada parametro
    part=np.zeros(n,int)
    for t in range(T): part+= (al<0)|(al<=t)
    used=np.ones(n,bool)
    P(f"s{s}: n={n}, asignados a una tarea={(al>=0).sum()}, siempre activos (alloc=-1, no podables)={(al<0).sum()}")
    P(f"  A completas  : {B_full} B  ({B_full/B_full:.2f}x)")
    P(f"  B diferencial (base dispersa idx+val + parches idx+val): {B_diff} B  ({B_diff/B_full:.2f}x)  reconstruccion bit-exacta={ok_diff}")
    P(f"  B' diferencial con base densa: {B_diff_dense_base} B  ({B_diff_dense_base/B_full:.2f}x)")
    P(f"  C esparso    : {B_sparse} B  ({B_sparse/B_full:.2f}x)  reconstruccion bit-exacta={ok_sparse}")
    P(f"  parametros usados por k configs (k=1..5): {[int((part[used]==k).sum()) for k in range(1,T+1)]}; media={part[used].mean():.2f}")
    # microbench indicativo (NumPy, CPU compartida)
    def tm(f,r=2000):
        t0=time.perf_counter()
        for _ in range(r): f()
        return (time.perf_counter()-t0)/r*1e6
    t=4
    t_full=tm(lambda: full[t].copy())
    t_sp=tm(lambda: np.where((al<0)|(al<=t),p,np.float32(0)))
    idxs=[np.flatnonzero(owned[k]) for k in range(T)]; vs=[p[i] for i in idxs]
    def chain():
        r=full[0].copy()
        for k in range(1,t+1): r[idxs[k]]=vs[k]
        return r
    t_df=tm(chain)
    P(f"  reconstruir config 4 (us, NumPy indicativo): completa(copia)={t_full:.1f}  esparso(where)={t_sp:.1f}  diferencial(cadena 4 parches)={t_df:.1f}")
    rows.append(dict(seed=s,n=n,full=B_full,diff=B_diff,sparse=B_sparse,tfull=t_full,tsp=t_sp,tdf=t_df))
json.dump(rows,open('contabilidad_packnet30.json','w'),indent=1)

# ---------- 5. Escalado analitico ----------
P("\n=== ESCALADO analitico (bytes, float32 = 4 B) capa d_in=d_out=d ===")
P("d   Z   denso Z*d^2*4   disperso(den=0.3,idx32)   pool+bitset(Z bits/peso)   pool+etiqueta(log2 Z+1 bits)")
for d in (32,256,1024):
    for Z in (5,20,100):
        n=d*d; dens=Z*n*4; disp=int(Z*0.3*n*8); bs=n*4+math.ceil(n*Z/8); lab=n*4+math.ceil(n*math.ceil(math.log2(Z+1))/8)
        P(f"{d:<5}{Z:<4}{dens:>14,}{disp:>20,}{bs:>26,}{lab:>26,}")
open('salida_analisis_memdim.txt','w').write('\n'.join(out))
