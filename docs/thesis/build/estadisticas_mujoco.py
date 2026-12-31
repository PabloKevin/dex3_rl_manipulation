"""Números de MuJoCo del capítulo 4 (configuración con corrección, _ns, y sin ella, _raw)."""
from estadisticas_bancos import *
from math import comb
def fisher(a,b,c,d):
    n=a+b+c+d;r=a+b;k=a+c;P=lambda x:comb(r,x)*comb(n-r,k-x)/comb(n,k);p0=P(a);return sum(P(x) for x in range(max(0,k-n+r),min(r,k)+1) if P(x)<=p0*(1+1e-9))
ok=lambda r:r["mj_deposited"] in("1","True","1.0")
nn=lambda v:[x for x in v if x is not None]
NV=lambda k:k[0]>=38
for z in("ns","raw"):
    print("=====",z); H=M0["hyb_bal",z]; K=M0["ik_bal",z]; I=I0["hyb_bal"]
    for j in J:
        d=M0[j,z]; e=nn([F(r,"reach_err_cm") for r in d.values()]); b=nn([F(r,"reach_err_belief_cm") for r in d.values()]); t=nn([F(r,"t_done") for r in d.values() if ok(r)])
        print(j,"err",round(med(e),2),len(e),"belief",round(med(b),2) if b else None,"t",round(med(t),1),max(t),round(q(t,.1),1),round(q(t,.9),1),"tries2",sum(F(r,"tries")==2 for r in d.values()),sum(F(r,"tries")==2 and ok(r) for r in d.values()),"drift",med(nn([F(r,"max_drift_cm") for r in d.values()])),"broken",sum(r["stem_broken"] in("1","True") for r in d.values()))
    for j in("hyb_bal","ik_bal"): d=M0[j,z]; print(j,"nunca usadas",W(sum(ok(r) for k,r in d.items() if NV(k)),sum(map(NV,d))),"usadas",W(sum(ok(r) for k,r in d.items() if not NV(k)),sum(not NV(k) for k in d)))
    X={k:F(I[k],"dist_sh") for k in H}; Z={k:F(I[k],"z_sh") for k in H}; s=lambda k:.35<=X[k]<.55
    a,b=[k for k in H if s(k)],[k for k in H if not s(k)]; print("35-55",W(sum(ok(H[k]) for k in a),len(a)),"fuera",W(sum(ok(H[k]) for k in b),len(b)))
    a,b=[k for k in a if k[0]>25],[k for k in b if k[0]>25]; x,y=sum(ok(H[k]) for k in a),sum(ok(H[k]) for k in b); print("agregados",x,len(a),y,len(b),fisher(x,len(a)-x,y,len(b)-y))
    print("noarr dist",sorted(round(X[k],2) for k in H if cat(H[k]["mj_outcome"])=="noarr")); print("tambien noarr en isaac",sum(cat(H[k]["mj_outcome"])=="noarr" and cat(I[k]["outcome"])=="noarr" for k in H), "isaac de esos", Counter(cat(I[k]["outcome"]) for k in H if cat(H[k]["mj_outcome"])=="noarr"))
    print("z",[(a,sum(ok(H[k]) for k in H if a<=Z[k]<b),sum(a<=Z[k]<b for k in H)) for a,b in((-9,-.3),(-.3,-.2),(-.2,-.1),(-.1,9))])
    mv=[k for k in K if not(K[k]["mj_outcome"].startswith("skip") or K[k]["mj_outcome"].startswith("IK re"))]; g=sum(ok(H[k]) and not ok(K[k]) for k in mv); l=sum(ok(K[k]) and not ok(H[k]) for k in mv); print("ik se mueve",len(mv),sum(ok(H[k]) for k in mv),sum(ok(K[k]) for k in mv),g,l,mc(g,l))
    g={}; [g.setdefault(cat(r["mj_outcome"]),[]).append(F(r,"close_off_cm")) for r in H.values() if F(r,"close_off_cm") is not None]; print("off",{k:(round(med(v),2),len(v)) for k,v in g.items()})
    pm=[k for k in K if K[k]["mj_outcome"].startswith("skip")]; print("sin plan",len(pm))
