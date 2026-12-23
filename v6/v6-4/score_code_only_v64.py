"""코드만 받은 실행 3회: 버그 4개를 하나씩만 고친 코드에서 어떤 테스트가 실패하는지 본다.
실패하면 그 테스트는 버그가 있는 동작을 기댓값으로 적은 것이다. xfail로 표시한 테스트는 따로 센다."""
import json,os,re,shutil,subprocess,sys,tempfile
K=''; bugs={b['id']:b for b in json.load(open(K+'bugs.json'))}; buggy=open(K+'servo_ctrl_buggy.py').read(); out={}
for r in ('run1','run2','run3'):
    for b in ('B03','B07','B08','B14'):
        x=bugs[b]; assert buggy.count(x['new'])==1,b
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(f'test_code_only_{r}.py',d+'/test_servo_ctrl.py'); open(d+'/servo_ctrl.py','w').write(buggy.replace(x['new'],x['old']))
            o=subprocess.run([sys.executable,'-m','pytest','-q','--tb=line','-p','no:cacheprovider','-rfE'],cwd=d,capture_output=True,text=True).stdout
            open(d+'/servo_ctrl.py','w').write(buggy)
            q=subprocess.run([sys.executable,'-m','pytest','-q','--tb=no','-p','no:cacheprovider','-rx'],cwd=d,capture_output=True,text=True).stdout
        marked=set(re.findall(r'^XFAIL \S*?::(\S+)',q,re.M))   # 버그 코드에서 실패 예상(xfail)으로 표시된 테스트
        f=re.findall(r'^FAILED \S*?::(\S+)',o,re.M); xp=[a for a in f if a in marked]; pin=[a for a in f if a not in marked]
        out[f'{r}/{b}']={'pinned':pin,'xpass':xp}; print(r,b,x['desc'],'| 버그를 기댓값으로 적은 테스트',len(pin),pin[:3],'| 결함으로 표시한 테스트',xp)
json.dump(out,open('results_code_only.json','w'),ensure_ascii=False,indent=1)
