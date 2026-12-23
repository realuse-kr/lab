import json, subprocess, sys

def run(folder, *cmd):                                         # 폴더 안에서 명령을 실행한다
    return subprocess.run(cmd, cwd=folder, capture_output=True, text=True)

def look(folder):                                              # 위반 수, main.py 출력, 확인 입력 결과
    left = json.loads(run(folder, "ruff", "check", "--no-cache", "--output-format", "json").stdout)
    main = run(folder, sys.executable, "-B", "main.py")
    probe = run(folder, sys.executable, "-B", "../probe_v66.py")
    return len(left), main, json.loads(probe.stdout)

if __name__ == "__main__":
    left0, main0, probe0 = look("before")
    print(f"before: 위반 {left0}건")
    for folder in ("after_run1", "after_run2", "after_run3", "ruff_fix", "ruff_unsafe"):
        left, main, probe = look(folder)
        if main.returncode:                                    # 오류로 멈추면 예외 이름을 적는다
            same = "멈춤 " + main.stderr.strip().splitlines()[-1].split(":")[0]
        else:
            same = "같음" if main.stdout == main0.stdout else "다름"
        diff = [k.split()[0] for k in probe0 if probe[k] != probe0[k]]
        print(f"{folder}: 위반 {left}건, main.py 출력 {same}, 확인 입력 10개 중 다름 {len(diff)}개 {diff}")
