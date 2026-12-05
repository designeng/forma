import sys, numpy as np
from scipy.optimize import minimize
exec(open('gen.py').read().split('K=129')[0])
looks=['AgX_-_Medium_High_Contrast','None','AgX_-_Low_Contrast','AgX_-_High_Contrast']
curves={lk:np.interp(np.linspace(0,1,129),np.linspace(0,1,1025),curve_from(lk)) for lk in looks}
refs={lk:ref(lk) for lk in looks}
def run(c, cur, IN, OUT):
    c=c@S2R.T; c=c@IN.T; c=np.log2(np.maximum(c,1e-10)); c=(c-MIN)/(MAX-MIN); c=np.clip(c,0,1)
    c=np.interp(c, np.linspace(0,1,129), cur); c=c@OUT.T; c=np.power(np.maximum(c,0),2.4); c=c@R2S.T; c=np.clip(c,0,1); return srgb(c)
def mats(x):
    # rows sum to 1 (grey preserved): parametrise 2 free entries per row
    IN=np.zeros((3,3)); OUT=np.zeros((3,3))
    for r in range(3):
        a,b=x[2*r],x[2*r+1]; IN[r]=[a,b,1-a-b] if r==0 else ([a,1-a-b,b] if r==1 else [a,b,1-a-b])
        a,b=x[6+2*r],x[7+2*r]; OUT[r]=[1-a-b,a,b] if r==0 else ([a,1-a-b,b] if r==1 else [a,b,1-a-b])
    return IN,OUT
def x_from(IN,OUT):
    x=[]
    x+= [IN[0,0],IN[0,1], IN[1,0],IN[1,2], IN[2,0],IN[2,1]]
    x+= [OUT[0,1],OUT[0,2], OUT[1,0],OUT[1,2], OUT[2,0],OUT[2,1]]
    return np.array(x)
INs=INSET/INSET.sum(1,keepdims=True); OUTs=OUTSET/OUTSET.sum(1,keepdims=True)
x0=x_from(INs,OUTs)
def loss(x):
    IN,OUT=mats(x); e=0
    for lk in looks: e+=np.mean(np.abs(run(lin,curves[lk],IN,OUT)-refs[lk]))
    return e/len(looks)*255
print("start", loss(x0))
r=minimize(loss,x0,method='Nelder-Mead',options={'maxiter':20000,'maxfev':20000,'xatol':1e-6,'fatol':1e-4})
r=minimize(loss,r.x,method='Powell',options={'maxiter':20000})
IN,OUT=mats(r.x); print("fit", loss(r.x))
np.set_printoptions(precision=7,suppress=True); print("IN=",repr(IN)); print("OUT=",repr(OUT))
for lk in looks+['AgX_-_Punchy','AgX_-_Very_High_Contrast','AgX_-_Very_Low_Contrast']:
    cur=np.interp(np.linspace(0,1,129),np.linspace(0,1,1025),curve_from(lk)); R=ref(lk)
    d=np.abs(run(lin,cur,IN,OUT)-R)*255; d0=np.abs(run(lin,cur,INSET,OUTSET)-R)*255
    print(f"{lk:28s} before mean {d0.mean():.2f} p95 {np.percentile(d0,95):.1f} max {d0.max():.1f} | after mean {d.mean():.2f} p95 {np.percentile(d,95):.1f} max {d.max():.1f}")
np.save('fitted.npy', np.stack([IN,OUT]))
