import csv,sys
from math import comb,sqrt
from statistics import median as med
from collections import Counter
R="/home/pablo_kevin/dex3_rl_manipulation/docs/thesis/benchmarks/"
J=("hyb_bal","ik_bal","hyb_fix","ik_fix","hyb_bal50")
def L(f): return {(int(r["seed"]),int(r["env"])):r for r in csv.DictReader(open(R+f))}
I0={j:L(f"bench/doc_{j}.csv") for j in J}; M0={(j,q):L(f"mjsm/doc_{j}_{q}.csv") for j in J for q in("ns","raw")}
def W(k,n,z=1.96): p=k/n;d=1+z*z/n;c=(p+z*z/2/n)/d;h=z*sqrt(p*(1-p)/n+z*z/4/n/n)/d;return f"{k}/{n}={100*p:.2f} ({100*(c-h):.2f} a {100*(c+h):.2f})"
def mc(g,l): n=g+l; return min(1,2*sum(comb(n,i) for i in range(min(g,l)+1))/2**n)
def F(r,c):
    try: v=float(r[c]); return v if v==v else None
    except: return None
def cat(o):
    for s,n in(("the hand ended","noarr"),("skipped","noarr"),("knocked","knock"),("nothing between","close"),("the apple slipped","slip"),("nothing in the hand","empty"),("dropped","transp"),("done","depo"),("released","depo"),("deposited","OK")):
        if o.startswith(s): return n
    return "?"+o
def q(v,p): v=sorted(v); x=(len(v)-1)*p; i=int(x); return v[i]+(x-i)*(v[min(i+1,len(v)-1)]-v[i])
def run(sel):
    I={j:{k:r for k,r in d.items() if sel(k)} for j,d in I0.items()}; M={j:{k:r for k,r in d.items() if sel(k)} for j,d in M0.items()}
    ok={j:{k:int(float(r["deposited"])) for k,r in d.items()} for j,d in I.items()}; mk={j:{k:int(r["mj_deposited"] in("1","True","1.0")) for k,r in d.items()} for j,d in M.items()}
    H=I["hyb_bal"]; o=ok["hyb_bal"]; n=len(H); print("N",n)
    for j in J:
        print(j,W(sum(ok[j].values()),n),dict(Counter(cat(r["outcome"]) for r in I[j].values())),"err",med([F(r,"reach_err_cm") for r in I[j].values() if F(r,"reach_err_cm") is not None]),sum(F(r,"reach_err_cm") is not None for r in I[j].values()),"push>2",sum((F(r,"appr_push_cm") or 0)>2 and F(r,"reach_err_cm") is not None for r in I[j].values()),"walks",sum((F(r,"walks") or 0)>0 for r in I[j].values()),"tries2",sum(F(r,"tries")==2 for r in I[j].values()),sum(F(r,"tries")==2 and ok[j][k] for k,r in I[j].items()),"regr",sum((F(r,"regrasps") or 0)>0 for r in I[j].values()),sum((F(r,"regrasps") or 0)>0 and ok[j][k] for k,r in I[j].items()))
    for j in("ik_bal","ik_fix"): print(j,Counter(r["outcome"] for r in I[j].values() if r["outcome"].startswith("skip")))
    a=[k for k in H if k[0]>=14]; b=[k for k in H if k[0]<14]; print("s14+",W(sum(o[k] for k in a),len(a)),"s11-13",W(sum(o[k] for k in b),len(b)) if b else "")
    print("err belief",med([F(r,"reach_err_belief_cm") for r in H.values() if F(r,"reach_err_belief_cm") is not None]))
    T=[F(H[k],"t_deposited") for k in H if o[k]]; print("t_dep",med(T),max(T),q(T,.1),q(T,.9),len(T)); print("phases",{c:med([F(H[k],c) for k in H if o[k] and F(H[k],c) is not None]) for c in("t_escape","t_reach","t_grasp","t_twist","t_detach","t_transport","t_active")})
    print("drift",med([F(r,"loco_drift_max_cm") for r in H.values()]),"fell",Counter(r["fell"] for r in H.values()),min(F(r,"loco_z_min") for r in H.values()))
    X={k:F(r,"dist_sh") for k,r in H.items()}; s=[k for k in H if .35<=X[k]<.55]; t=[k for k in H if k not in set(s)]; print("35-55",W(sum(o[k] for k in s),len(s)),"fuera",W(sum(o[k] for k in t),len(t)),[ (sum(o[k] for k in H if a<=X[k]<b),sum(a<=X[k]<b for k in H)) for a,b in((0,.35),(.35,.4),(.4,.45),(.45,.5),(.5,.55),(.55,9))])
    print("noarr dist",sorted(round(X[k],3) for k in H if cat(H[k]["outcome"])=="noarr"))
    def four(A,B,K): return "solo B %d, solo A %d, ambos %d, ninguno %d"%(sum(B[k]>A[k] for k in K),sum(A[k]>B[k] for k in K),sum(A[k]and B[k] for k in K),sum(not A[k] and not B[k] for k in K))+f" p={mc(sum(B[k]>A[k] for k in K),sum(A[k]>B[k] for k in K)):.3g}"
    for A,B in(("ik_bal","hyb_bal"),("ik_fix","hyb_fix"),("hyb_bal","hyb_fix"),("ik_bal","ik_fix"),("hyb_bal","hyb_bal50")):
        print(A,B,"I:",four(ok[A],ok[B],H)); [print("   mj",z,four(mk[A,z],mk[B,z],H)) for z in("ns","raw")]
    mv=[k for k in H if not I["ik_bal"][k]["outcome"].startswith("skip")]; print("ik se mueve",len(mv),"hyb",sum(o[k] for k in mv),"ik",sum(ok["ik_bal"][k] for k in mv),four(ok["ik_bal"],o,mv))
    for j in J:
        for z in("ns","raw"): print("mj",j,z,W(sum(mk[j,z].values()),n),"vs isaac",four(ok[j],mk[j,z],H),dict(Counter(cat(r["mj_outcome"]) for r in M[j,z].values())))
    for j in("hyb_bal","hyb_bal50"):
        d=I[j]; P={k:F(r,"apple_force_max_N") or 0 for k,r in d.items()}; C={k:F(r,"ff_carry_mean_N") for k,r in d.items() if F(r,"ff_carry_mean_N") is not None}
        print(j,"Fmax med",med(P.values()),">24.33",sum(v>24.33 for v in P.values()),">11.23",sum(v>11.23 for v in P.values()),">100",sum(v>100 for v in P.values()),"thr",sum(P[k]>F(d[k],"damage_thr_N") for k in d),"dep sin thr",sum(P[k]<=F(d[k],"damage_thr_N") and ok[j][k] for k in d),"dep<=11.23",sum(P[k]<=11.23 and ok[j][k] for k in d),"dep<=24.33",sum(P[k]<=24.33 and ok[j][k] for k in d),"carry",med(C.values()),len(C),sum(v>11.23 for v in C.values()),"dep carry>11",sum(ok[j][k] and v>11.23 for k,v in C.items()))
    print("thr",med([F(r,"damage_thr_N") for r in H.values()]),min(F(r,"damage_thr_N") for r in H.values()),max(F(r,"damage_thr_N") for r in H.values()))
    print("off",{c+("_"+c2 if c2 else ""):(round(med(v),2),len(v)) for c,c2,v in[(c,"",[F(r,"close_off_cm") for r in H.values() if cat(r["outcome"])==c and F(r,"close_off_cm") is not None]) for c in("OK","slip","empty","transp","depo")] if v},"transp sub",{oo:(round(med([F(r,"close_off_cm") for r in H.values() if r["outcome"]==oo]),2),sum(r["outcome"]==oo for r in H.values())) for oo in {r["outcome"] for r in H.values() if r["outcome"].startswith("dropped")}})
    g={}; [g.setdefault(r["push_seated"],[]).append(o[k]) for k,r in H.items()]; print("seated",{k:(len(v),sum(v)) for k,v in g.items()})
    print("arc",Counter(r["arc_deg"] for r in H.values()),"cause",Counter(r["stem_break_cause"] for r in H.values()),"cause|arc",Counter(r["stem_break_cause"] for r in H.values() if r["arc_deg"] not in("","nan")))
    Z={k:F(r,"z_sh") for k,r in H.items()}; print("z",[(a,sum(o[k] for k in H if a<=Z[k]<b),sum(a<=Z[k]<b for k in H)) for a,b in((-9,-.3),(-.3,-.2),(-.2,-.1),(-.1,9))],"yaw?")
if __name__=="__main__":
    run((lambda k:k[0]<=25) if sys.argv[1]=="240" else (lambda k:k[0]>25) if sys.argv[1]=="160" else (lambda k:True))
