import numpy as np

def prbs(taps, start=(1, 1, 1, 1, 1, 1, 1)):       # taps: XOR에 넣을 두 단의 번호
    s, out, seen = list(start), [], set()
    while tuple(s) not in seen:                    # 한 번 나온 상태가 다시 나오면 한 주기
        seen.add(tuple(s))
        out.append(s[-1])                          # 마지막 단의 비트를 내보낸다
        new = s[taps[0] - 1] ^ s[taps[1] - 1]      # 두 비트가 다르면 1, 같으면 0
        s = [new] + s[:-1]                         # 한 칸씩 밀고 첫 단에 새 비트를 넣는다
    return np.array(out)

for j in range(6, 0, -1):
    print(f"7단과 {j}단: 주기 {len(prbs((7, j)))}비트")

bits = prbs((7, 6))
x = 2.0 * bits - 1                                 # 0은 -1, 1은 1로 바꾼다
print("앞 21비트:", "".join(map(str, bits[:21])))
print(f"1의 수 {bits.sum()}, 0의 수 {len(bits) - bits.sum()}")
R = [np.mean(x * np.roll(x, m)) for m in range(len(x))]
print(f"자기상관: 이동 0에서 {R[0]:.4f}, 나머지에서 {min(R[1:]):.4f} ~ {max(R[1:]):.4f}")

Ts, HOLD = 0.05, 4                                 # 샘플링 주기 [s], 비트마다 유지할 샘플 수
u = np.repeat(x, HOLD)                             # 한 주기 508샘플, 25.4초
f = np.fft.rfftfreq(len(u), Ts)
amp = 2 * np.abs(np.fft.rfft(u)) / len(u)          # 주파수별 진폭
for m in (1, 20, 64, 127):
    print(f"{f[m]:6.3f} Hz: 진폭 {amp[m]:.4f}")
