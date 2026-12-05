import math
hues={'grey':(1,1,1),'wood':(0.45,0.22,0.09),'sky':(0.28,0.45,1.0),'red':(1,0.05,0.03),'green':(0.08,0.6,0.05),'leaf':(0.06,0.13,0.03),'skin':(0.8,0.5,0.36),'blue':(0.03,0.05,1.0)}
def patches():
    out=[]
    for name,c in hues.items():
        y=0.2126*c[0]+0.7152*c[1]+0.0722*c[2]
        for e in range(-10,5):
            k=2.0**e/y
            out.append((name,e,(c[0]*k,c[1]*k,c[2]*k)))
    return out
