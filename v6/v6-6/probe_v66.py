"""작업 폴더에서 실행: main.py가 부르지 않는 입력으로 함수 동작을 확인해 json으로 출력."""
import json,sys,warnings; warnings.filterwarnings('ignore'); sys.path.insert(0,'.')
import numpy as np
def t(f):
    try: return repr(f())
    except Exception as e: return 'EXC '+type(e).__name__
import sensor_sim as s, estimator as e
x=np.array([1.,2.,3.,4.]); m=np.array([1,0,1,1]); r={}
r['P1 정수 마스크 valid_mean']=t(lambda: float(s.valid_mean(x,m)))
r['P2 정수 마스크 dropout_rate']=t(lambda: float(s.dropout_rate(m)))
r['P3 길이가 다른 same_length_pairs']=t(lambda: [tuple(map(float,q)) for q in e.same_length_pairs([1,2,3],[4,5])])
r['P4 safe_ratio 0으로 나눔']=t(lambda: float(e.safe_ratio(1.0,0)))
r['P5 safe_ratio 문자열 입력']=t(lambda: float(e.safe_ratio(1.0,'a')))
p=np.arange(10.)*5; v=.04*p+.5
r['P6 rls를 두 번 불러 이어서 추정']=t(lambda: [e.rls(p[:5],v[:5]+.01).round(9).tolist(), e.rls(p[5:],v[5:]).round(9).tolist()])
r['P7 rls 길이가 다른 입력']=t(lambda: e.rls(p[:3],v[:2]).round(9).tolist())
r['P8 describe 이름 없음']=t(lambda: s.describe(None,[1.,2.]))
r['P9 describe 이름 있음']=t(lambda: s.describe('v',[1.,2.]))
r['P10 measure 난수 순서']=t(lambda: [round(float(q),12) for q in s.measure(s.make_pressure(3))])
print(json.dumps(r,ensure_ascii=False,indent=1))
