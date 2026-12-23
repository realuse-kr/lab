"""작업 폴더에서 실행: 정리 전후 press_calc의 동작 22가지를 json으로 출력. 부동소수점은 repr 그대로 비교."""
import json,sys,copy; sys.path.insert(0,'.')
import press_calc as pc
r={}
def norm(x):
    if isinstance(x,(list,tuple)): return [norm(i) for i in x]
    if x is None or isinstance(x,(str,bool)): return x
    return repr(float(x))
def t(name,f):
    try: r[name]=json.dumps(norm(f()),ensure_ascii=False)
    except Exception as e: r[name]='EXC '+type(e).__name__
a,b=pc.simdata(300,seed=3)
def d(): return copy.deepcopy(a),copy.deepcopy(b)
t('Q01 simdata 결측 없음',lambda: pc.simdata(50,seed=5))
t('Q02 simdata 결측 10 %',lambda: pc.simdata(50,seed=5,bad=0.1))
t('Q03 배치 추정',lambda: pc.proc(*d(),0))
A2,B2=pc.simdata(300,seed=4,bad=0.1); B2[7]=6.2; B2[9]=-0.3
t('Q04 배치 추정(결측과 범위 밖 값)',lambda: pc.proc(list(A2),list(B2),0))
def q5(): y=list(B2); pc.proc(list(A2),y,0); return [y[7],y[9]]
t('Q05 배치 추정 뒤 입력 목록의 범위 밖 값',q5)
t('Q06 배치 추정(유효 1개)',lambda: pc.proc([1.0,2.0],[-999,1.0],0))
t('Q07 배치 추정(압력이 모두 같음)',lambda: pc.proc([5.0,5.0,5.0],[1.0,1.1,1.2],0))
t('Q08 RLS',lambda: pc.proc(*d(),1))
t('Q09 RLS 망각계수 0.98',lambda: pc.proc(*d(),1,lam=0.98))
t('Q10 RLS(결측과 범위 밖 값)',lambda: pc.proc(list(A2),list(B2),1))
t('Q11 RLS 중간 기록 n=25',lambda: pc.proc(list(A2),list(B2),1,25))
t('Q12 변환(음수와 결측)',lambda: pc.proc([0.04,0.5],[0.4,-999,1.23456,4.9],2))
t('Q13 이동 평균 n=0',lambda: pc.proc(None,b[:20],3))
t('Q14 이동 평균 n=3, 결측 연속',lambda: pc.proc(None,[-999,-999,1.0,2.0,-999,-999,-999,-999,4.0],3,3))
t('Q15 정의되지 않은 mode',lambda: pc.proc(*d(),9))
def q16(): pc.proc(*d(),9); return pc.flag
t('Q16 정의되지 않은 mode 뒤 flag',q16)
def q17(): pc.proc(*d(),1,lam=0.98); return pc.lastgain
t('Q17 RLS 뒤 lastgain',q17)
t('Q18 stat(결측 포함)',lambda: pc.stat([1.0,2.0,-999,4.0]))
t('Q19 stat(1개)',lambda: pc.stat([3.0]))
t('Q20 report 결측 포함',lambda: pc.report(list(A2),list(B2)))
t('Q21 report 이득 벗어남과 적합 불가',lambda: [pc.report([0.0,50.0,100.0],[0.5,2.8,5.0]),pc.report([1.0],[1.0])])
def q22():
    s=[]
    for i in range(105): n=pc.addrec('x',i,s)
    k0=len(pc.DATA); pc.addrec('y',1); return [n,s[0][1],len(pc.DATA)-k0]
t('Q22 addrec 100개 제한과 기본 저장소',q22)
print(json.dumps(r,ensure_ascii=False,indent=1))
