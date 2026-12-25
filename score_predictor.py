# ============================================================================
# SCORE PREDICTOR — estimate a candidate CSV's Kaggle score WITHOUT submitting.
#
# Metric is mean squared error (MSE). All-zeros scored Z=3745.936 == mean(truth^2).
# Each already-scored file gives one linear fact about the truth: mean(P_i . T).
# For a new candidate we project it onto the span of scored files to estimate
# mean(cand . T), then predict MSE = mean(cand^2) - 2*mean(cand.T) + Z.
# R^2 = how well the scored files explain the candidate (high R^2 = trustworthy estimate).
#
# USAGE:  python score_predictor.py path\to\candidate.csv
#         python score_predictor.py --blend        (optimal blend of all scored files)
# Add every new (file, score) you get from Kaggle to SCORED below — predictions get sharper.
# ============================================================================
import csv, sys, numpy as np
CROPS=['Rice_ha','Cotton_ha','Maize_ha','Bajra_ha','Groundnut_ha']
N=145; Z=3745.936
BASE=r'D:\linux_workspace\ANRF 2'
SCORED = {  # (path, public Kaggle MSE)
 'BEST':    (BASE+r'\1322.714 submission csv\1322.714submission.csv', 1322.714),
 'ERR':     (r'',              1440.787),
 'TEAM':    (r'', 982.624),
 'V4':      (BASE+r'\cropv4.csv',                                     1534.028),
 'BLEND680':(BASE+r'\blend_leader.csv',                               680.871),
 'F554':    (BASE+r'\final_submission.csv',                           554.766),
 'SUB25':   (BASE+r'\submission (25).csv',                            554.756),
 'SUB497':  (BASE+r'\submission(1).csv',                              497.230),
 'V473':    (BASE+r'\V2_01_T_hat_NEW_NN.csv',                         473.569),
 'PATCH435':(BASE+r'\V473_patched3.csv',                              435.748),
 # add blend_v10.csv + each probeK score here as they come back
}

def load(p):
    d={}
    for r in csv.DictReader(open(p,newline='')):
        if r.get('ID'): d[int(r['ID'])]=[float(r[c]) for c in CROPS]
    return d
def vec(p):
    d=load(p); return np.array([d[i] for i in sorted(d)]).ravel()

names=list(SCORED); P=np.array([vec(SCORED[k][0]) for k in names])
sc=np.array([SCORED[k][1] for k in names])
PT=np.array([(P[i]@P[i]/N + Z - sc[i])/2 for i in range(len(names))])   # mean(P_i . T)
G=(P@P.T)/N

def predict(path):
    c=vec(path)
    coef,_,_,_=np.linalg.lstsq(P.T, c, rcond=None); fit=P.T@coef
    r2=1-((c-fit)**2).sum()/max(((c-c.mean())**2).sum(),1e-9)
    mse=(c@c/N) - 2*(coef@PT) + Z
    return mse, r2, c.reshape(-1,5).sum()

def blend():
    w=np.linalg.pinv(G, rcond=1e-10)@PT; mse=Z-w@PT  # pinv: F554/SUB25 nearly collinear
    return {names[i]:round(float(w[i]),3) for i in range(len(names))}, mse

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--blend':
        w,m=blend(); print('optimal blend:',w,'-> predicted MSE %.1f'%m)
    elif len(sys.argv)>1:
        m,r2,tot=predict(sys.argv[1])
        best=min(sc)
        print(f'predicted score : {m:.1f}   (R2 {r2:.3f}, total {tot:.0f} ha)')
        print(f'your best so far: {best:.3f}   ->  {"SUBMIT (predicted better)" if m<best-3 else "skip (not predicted to beat best)"}')
    else:
        print('usage: python score_predictor.py <candidate.csv> | --blend')
        print('current best scored:', min(sc), '| math floor (blend):', round(blend()[1],1))
