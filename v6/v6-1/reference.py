import itertools, json, numpy as np
from scipy.linalg import expm
A=np.array([[-10.,0],[50.,-50.]]); B=np.array([[10.],[0.]])
h=1e-3; M=expm(np.block([[A,B],[np.zeros((1,3))]])*h); Ad,Bd=M[:2,:2],M[:2,2]
def sim(step=1.0,t_end=1.0,rule="backward",delay=0,clampaw=True):
    n=int(round(t_end/h)); x=np.zeros(2); I=0.; ep=0.; u=0.; pend=0.; Y=[];U=[]
    for k in range(n+1):
        if k%10==0:
            e=step-x[1]; T=.01
            inc={"backward":20*T*e,"forward":20*T*ep if k else 0,"tustin":20*T*(e+ep)/2 if k else 20*T*e/2}[rule]
            # forward: P(e_k)+I_k, I_{k+1}=I_k+Ki T e_k
            c=I+inc; raw=2*e+c; new=min(1.8,max(-1.8,raw))
            if not(clampaw and raw!=new and (raw-new)*e>0): I=c
            else: new=min(1.8,max(-1.8,2*e+I))
            ep=e
            if delay: u,pend=pend,new
            else: u=new
        Y.append(x[1]);U.append(u)
        x=Ad@x+Bd*(u+(-.2 if k>=500 else 0))
    return np.arange(n+1)*h,np.array(Y),np.array(U)
def met(t,y,s):
    m=t<.5; yy=y[m]; os=max(0,(yy.max()-s)/s*100); bad=np.where(abs(yy-s)>.02*s)[0]; return os,(t[m][bad[-1]+1] if len(bad) and bad[-1]+1<m.sum() else np.nan)
if __name__=="__main__":
    wn,z=1000**.5,50/2/1000**.5; print("연속 해석 오버슈트",100*np.exp(-np.pi*z/np.sqrt(1-z*z)))
    for s in (.5,1.):
        for r,d in itertools.product(("backward","forward","tustin"),(0,1)):
            t,y,u=sim(s,1.,r,d); print(s,r,d,[round(float(v),3) for v in met(t,y,s)],"u max",u.max(), "min after dist",round(y[500:].min(),4))
