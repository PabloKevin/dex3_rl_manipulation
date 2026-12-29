import re,collections as C
import os,subprocess,tempfile
# Puntos de la figura 8 de Li et al. (2016), leidos del grafico vectorial del PDF
_pdf=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','Characterizing apple picking patterns for robotic harvesting.pdf')
_svg=os.path.join(tempfile.mkdtemp(),'p5.svg'); subprocess.run(['pdftocairo','-svg','-f','5','-l','5',_pdf,_svg],check=True); s=open(_svg).read()
P=[]
for m in re.finditer(r'<path ([^>]*)/>',s):
    a=m.group(1); d=re.search(r' ?\bd="([^"]*)"',a); st=re.search(r'stroke="([^"]*)"',a); fi=re.search(r'fill="([^"]*)"',a); tr=re.search(r'transform="matrix\(([^)]*)\)"',a)
    if not d: continue
    n=list(map(float,re.findall(r'-?\d+\.?\d*',d.group(1))))
    if len(n)<4: continue
    x,y=n[0::2],n[1::2]
    T=list(map(float,tr.group(1).replace(',',' ').split())) if tr else [1,0,0,1,0,0]
    X=[T[0]*u+T[2]*v+T[4] for u,v in zip(x,y)];Y=[T[1]*u+T[3]*v+T[5] for u,v in zip(x,y)]
    P.append((st and st.group(1),fi and fi.group(1),min(X),max(X),min(Y),max(Y),len(n)))
import numpy as np
F=lambda y:(707.47-y)/(707.47-601.13)*25
D=[]
for p in P:
    if p[0] is None or not p[2]>370: continue
    xc=(p[2]+p[3])/2; yc=(p[4]+p[5])/2
    if min(abs(xc-g) for g in (377.54,446.56,515.57))>0.5: continue   # leyenda
    a=min((10,20,30),key=lambda g:abs(xc-{10:377.54,20:446.56,30:515.57}[g]))
    if p[0].startswith('rgb(29') and abs(p[4]-p[5])>2 and yc>610: D.append((a,'contra',F(yc)))
    if p[0].startswith('rgb(74') and yc>604 and p[2]<518 : D.append((a,'favor',F(yc)))
print('=====');A=np.array([d[0] for d in D],float);Y=np.array([d[2] for d in D]);S=np.array([d[1] for d in D])
D2=[(a,s) for a in(10,20,30) for s in('contra','favor')]
for a,s in D2: v=np.sort(Y[(A==a)&(S==s)]);print(a,s,len(v),np.round(v,1),'media',round(v.mean(),2))
for s in('contra','favor'): print(s,np.round(np.polyfit(A[S==s],Y[S==s],2),4))
c=np.polyfit(A,Y,2);print('conjunto',np.round(c,4))
J=.015*A**2-1.155*A+26.09; r=Y/J
for a in(10,20,30): q=r[A==a];print(a,'ratio min/max',q.min().round(2),q.max().round(2),'media',q.mean().round(2),'sd',q.std(ddof=1).round(2))
print('todos pct 0,5,10,25,50,75,90,95,100',np.percentile(r,[0,5,10,25,50,75,90,95,100]).round(2),'media',r.mean().round(3),'sd',r.std(ddof=1).round(3),'dentro .6-1.5',((r>=.6)&(r<=1.5)).sum(),'dentro .8-1.5',((r>=.8)&(r<=1.5)).sum(), 'n',len(r))
for lo,hi in((.6,1.5),(.5,1.6),(.8,1.5)): print(lo,hi,'KS',max(np.abs(np.searchsorted(np.sort(r),x,side='right')/len(r)-np.clip((x-lo)/(hi-lo),0,1)) for x in np.linspace(.3,1.8,600)).round(3),'media',(lo+hi)/2)

# Figura 7: angulo de desprendimiento por flexion sola (sin traccion)
D7=[]
for p in P:
    xc=(p[2]+p[3])/2; yc=(p[4]+p[5])/2
    if p[0] is None or not 100<xc<290 or not 595<yc<700: continue
    if p[0].startswith('rgb(29') and abs(p[4]-p[5])>2: D7.append(('contra',20+10*(xc-74.78)/34.578))
    if p[0].startswith('rgb(74'): D7.append(('favor',20+10*(xc-74.78)/34.578))
A7=np.array([d[1] for d in D7])
print('=== flexion sola: n',len(A7),'min/max',A7.min().round(1),A7.max().round(1))
for s_ in('contra','favor'): v=np.array([d[1] for d in D7 if d[0]==s_]); print(s_,len(v),'media',v.mean().round(1),'sd',v.std(ddof=1).round(1))
print('S_RATIO =',np.sort(r).round(3).tolist()); print('BEND_DEG =',np.sort(A7).round(1).tolist())
