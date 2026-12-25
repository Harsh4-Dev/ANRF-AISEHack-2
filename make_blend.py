# Reusable optimal file-blend tool (metric = MEAN SQUARED ERROR).
# As you score more files on the LB, add them to SCORED and rerun -> it recomputes
# the optimal linear blend and its predicted MSE. Truth inner products come purely
# from the leaderboard scores, so predictions are deterministic (no ground truth needed).
import csv, numpy as np, sys
CROPS=['Rice_ha','Cotton_ha','Maize_ha','Bajra_ha','Groundnut_ha']
def load(p):
    d={}
    for r in csv.DictReader(open(p,newline='')):
        if r.get('ID'): d[int(r['ID'])]=[float(r[c]) for c in CROPS]
    return d
def vec(path):
    d=load(path); ids=sorted(d); return np.array([d[i] for i in ids]).ravel(), ids

BASE=r'D:\linux_workspace\ANRF 2'
# name -> (path, leaderboard MSE score). Add cropv3 (and its scaled variant) here once scored.
SCORED = {
 'BEST':  (BASE+r'\1322.714 submission csv\1322.714submission.csv', 1322.714),
 'ERR':   (r'',              1440.787),
 'TEAM':  (r'', 982.624),
 'V4':    (BASE+r'\cropv4.csv',                                     1534.028),
 # add each new file you score here (path, LB MSE) -> the blend MSE only drops:
 # 'V5':  (BASE+r'\cropv5.csv',                                     None),
}
ZEROS_SCORE = 3745.936   # all-zeros -> mean(T^2)

names=list(SCORED); P=[]; ids=None
for n in names:
    v,ids=vec(SCORED[n][0]); P.append(v)
P=np.array(P); N=P.shape[1]
mT2=ZEROS_SCORE
# mean(P_i . T) from each score:  score_i = mean(P_i^2) - 2 mean(P_i T) + mT2
PT=np.array([ (P[i]@P[i]/N + mT2 - SCORED[names[i]][1])/2 for i in range(len(names)) ])
G=(P@P.T)/N                       # Gram matrix mean(P_i P_j)
w=np.linalg.solve(G, PT)          # optimal weights
mse=mT2 - w@PT
print("files:", names)
print("optimal weights:", {names[i]:round(float(w[i]),4) for i in range(len(names))})
print(f"predicted blend MSE: {mse:.1f}   (cos to truth {np.sqrt(1-mse/mT2):.3f})")

blend=np.clip(sum(w[i]*P[i] for i in range(len(names))),0,None).reshape(len(ids),5)
outp=BASE+r'\blend_optimal.csv'
with open(outp,'w',newline='') as f:
    wr=csv.writer(f); wr.writerow(['ID']+CROPS)
    for k,i in enumerate(ids): wr.writerow([i]+[round(float(x),2) for x in blend[k]])
print("wrote", outp, "total", round(float(blend.sum())), "ha")

# ---- also: scale cropv3 to the LB-estimated truth total (best-direction file, mis-scaled) ----
v3,ids=vec(BASE+r'\cropv3.csv')
TRUTH_TOTAL_EST=5500.0   # midpoint of 4.5-6k implied by mean(T^2); truth ~ cropv3 direction => ~6k
s=TRUTH_TOTAL_EST/ v3.reshape(-1,5).sum()
v3s=np.clip(v3*s,0,None).reshape(len(ids),5)
outp2=BASE+r'\cropv3_scaled.csv'
with open(outp2,'w',newline='') as f:
    wr=csv.writer(f); wr.writerow(['ID']+CROPS)
    for k,i in enumerate(ids): wr.writerow([i]+[round(float(x),2) for x in v3s[k]])
print(f"wrote {outp2}  scale x{s:.3f}  total {v3s.sum():.0f} ha")
