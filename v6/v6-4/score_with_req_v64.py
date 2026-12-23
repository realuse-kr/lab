"""에이전트가 쓴 테스트를 정상 코드와 버그 16개에 돌려 어떤 버그에서 실패하는지 센다."""
import json,os,shutil,subprocess,sys,tempfile,re
K=''
good=open(K+'servo_ctrl.py').read(); buggy=open(K+'servo_ctrl_buggy.py').read(); bugs=json.load(open(K+'bugs.json'))
def run(test,code):
    with tempfile.TemporaryDirectory() as d:
        shutil.copy(test,d+'/test_servo_ctrl.py'); open(d+'/servo_ctrl.py','w').write(code)
        o=subprocess.run([sys.executable,'-m','pytest','-q','--tb=no','-p','no:cacheprovider','-rfE'],cwd=d,capture_output=True,text=True,timeout=300).stdout
        f=sorted(set(re.findall(r'^(?:FAILED|ERROR) \S*?::(\S+)',o,re.M))); return o.strip().splitlines()[-1],f
out={}
for r in ['with_req_run1','with_req_run2','with_req_run3']:
    t='test_'+r+'.py'
    if not os.path.exists(t): print(r,'없음'); continue
    g=run(t,good); b=run(t,buggy); det={x['id']:run(t,good.replace(x['old'],x['new']))[1] for x in bugs}
    out[r]={'good':g,'buggy':b,'bugs':det}
    print(r,'정상:',g[0],'| 버그 코드:',b[0],'| 검출',sum(bool(v) for v in det.values()),'/',len(bugs),'놓침',[k for k,v in det.items() if not v])
json.dump(out,open('results_with_req.json','w'),ensure_ascii=False,indent=1)
