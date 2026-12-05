import sys, numpy as np, itertools
from PIL import Image
from patches import patches
P=patches(); n=len(P); lin=np.array([c for _,_,c in P])
def ref(lk):
    r=np.asarray(Image.open(f'blender_{lk}.png')).astype(np.float64); r=r/(65535.0 if r.max()>255 else 255.0)
    return r.reshape(n,-1)[:,:3]
# GLSL mat3(vec3 a, vec3 b, vec3 c) = columns -> transpose for numpy row-major
INSET=np.array([[0.856627153315983,0.137318972929847,0.11189821299995],[0.0951212405381588,0.761241990602591,0.0767994186031903],[0.0482516061458583,0.101439036467562,0.811302368396859]]).T
OUTSET=np.array([[1.1271005818144368,-0.1413297634984383,-0.14132976349843826],[-0.11060664309660323,1.157823702216272,-0.11060664309660294],[-0.016493938717834573,-0.016493938717834257,1.2519364065950405]]).T
S2R=np.array([[0.6274,0.3293,0.0433],[0.0691,0.9195,0.0114],[0.0164,0.0880,0.8956]])
R2S=np.linalg.inv(S2R)
MIN,MAX=-12.47393,4.026069
def sig(x):
    x2=x*x; x4=x2*x2
    return 15.5*x4*x2-40.14*x4*x+31.96*x4-6.868*x2*x+0.4298*x2+0.1191*x-0.00232
def srgb(x): return np.where(x<=0.0031308,12.92*x,1.055*np.power(np.maximum(x,0),1/2.4)-0.055)
def agx(c, con=1.0, piv=0.0, sat=1.0, slope=1.0, offset=0.0, power=1.0):
    c=c@S2R.T; c=c@INSET.T; c=np.log2(np.maximum(c,1e-10)); c=(c-MIN)/(MAX-MIN)
    # look (grading in log space)
    if sat!=1.0:
        y=c@np.array([0.2126,0.7152,0.0722]); c=y[:,None]+(c-y[:,None])*sat
    c=(c-piv)*con+piv
    c=np.clip(c,0,1); c=sig(c); c=c@OUTSET.T; c=np.power(np.maximum(c,0),2.2); c=c@R2S.T; c=np.clip(c,0,1)
    return srgb(c)
base=agx(lin); d=np.abs(base-ref('None'))*255
print("base vs Blender None: mean %.2f max %.1f"%(d.mean(),d.max()))
for lk in ['AgX_-_Medium_High_Contrast','AgX_-_Base_Contrast','AgX_-_Punchy']:
    R=ref(lk); best=(1e9,)
    for con in np.arange(0.8,1.6,0.02):
        for piv in np.arange(0.3,0.75,0.01):
            for sat in [0.9,1.0,1.1,1.2,1.3,1.4,1.5]:
                e=np.abs(agx(lin,con,piv,sat)-R).mean()*255
                if e<best[0]: best=(e,con,piv,sat)
    e,con,piv,sat=best; dd=np.abs(agx(lin,con,piv,sat)-R)*255
    print(f"{lk}: contrast={con:.2f} pivot={piv:.2f} sat={sat:.2f} -> mean {dd.mean():.2f} max {dd.max():.1f}")

print("--- variants")
def agx2(c, eot=2.2, enc='srgb', outset=True, s2r=True):
    if s2r: c=c@S2R.T
    c=c@INSET.T; c=np.log2(np.maximum(c,1e-10)); c=(c-MIN)/(MAX-MIN); c=np.clip(c,0,1); c=sig(c)
    if outset: c=c@OUTSET.T
    c=np.power(np.maximum(c,0),eot)
    if s2r: c=c@R2S.T
    c=np.clip(c,0,1)
    return srgb(c) if enc=='srgb' else np.power(c,1/2.2) if enc=='g22' else np.power(c,1/2.4)
R=ref('None')
for eot in (2.2,2.4):
  for enc in ('srgb','g22','g24'):
    for outset in (True,False):
      for s2r in (True,False):
        dd=np.abs(agx2(lin,eot,enc,outset,s2r)-R)*255
        print(f"eot={eot} enc={enc:4s} outset={outset!s:5s} rec2020={s2r!s:5s} mean {dd.mean():5.2f} max {dd.max():5.1f}")

print("--- measured curve")
def inv_srgb(x): return np.where(x<=0.04045,x/12.92,((x+0.055)/1.055)**2.4)
def curve_from(lk):
    r=np.asarray(Image.open(f'ramp_{lk}.png')).astype(np.float64); r=r/(65535.0 if r.max()>255 else 255.0)
    g=r.reshape(-1,r.shape[-1] if r.ndim>2 else 1)[:,0]
    # display -> linear display -> undo 2.4 EOTF => sigmoid output (grey: matrices are identity on grey)
    return np.power(inv_srgb(g),1/2.4)
CURVE=curve_from('None'); K=len(CURVE)
def sig_lut(x, curve=CURVE):
    return np.interp(x, np.linspace(0,1,len(curve)), curve)
def agx3(c, curve=CURVE, sat=1.0):
    c=c@S2R.T; c=c@INSET.T; c=np.log2(np.maximum(c,1e-10)); c=(c-MIN)/(MAX-MIN); c=np.clip(c,0,1); c=sig_lut(c,curve)
    if sat!=1.0:
        y=c@np.array([0.2126,0.7152,0.0722]); c=y[:,None]+(c-y[:,None])*sat
    c=c@OUTSET.T; c=np.power(np.maximum(c,0),2.4); c=c@R2S.T; c=np.clip(c,0,1); return srgb(c)
for lk in ['None','AgX_-_Medium_High_Contrast','AgX_-_Base_Contrast','AgX_-_Punchy']:
    R=ref(lk); best=None
    for sat in np.arange(0.8,1.8,0.02):
        dd=np.abs(agx3(lin,curve_from(lk),sat)-R)*255
        if best is None or dd.mean()<best[0]: best=(dd.mean(),dd.max(),sat)
    print(f"{lk}: measured curve, best sat {best[2]:.2f}: mean {best[0]:.2f} max {best[1]:.1f}")
print("--- worst patches (MHC)")
lk='AgX_-_Medium_High_Contrast'; R=ref(lk); O=agx3(lin,curve_from(lk))
err=np.abs(O-R).max(axis=1)*255
for i in np.argsort(-err)[:8]:
    print(P[i][0],P[i][1],np.round(R[i]*255).astype(int),np.round(O[i]*255).astype(int))
