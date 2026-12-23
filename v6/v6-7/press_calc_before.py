# pressure sensor calc  v3 (do not touch!!)
import numpy as np
import math

DATA = []
flag = 0
lastgain = None


def proc(a, b, mode=0, n=0, lam=1.0, out=None, dbg=False):
    # a : pressure  b : voltage
    global flag, lastgain
    r = []
    if mode == 0:
        # batch
        s1 = 0.0
        s2 = 0.0
        s3 = 0.0
        s4 = 0.0
        c = 0
        for i in range(0, len(a)):
            if b[i] == -999:
                continue
            if b[i] < 0.0 or b[i] > 5.0:
                b[i] = -999
                continue
            s1 = s1 + a[i]
            s2 = s2 + b[i]
            s3 = s3 + a[i] * a[i]
            s4 = s4 + a[i] * b[i]
            c = c + 1
        if c < 2:
            return None
        d = c * s3 - s1 * s1
        if d == 0:
            return None
        g = (c * s4 - s1 * s2) / d
        o = (s2 - g * s1) / c
        lastgain = g
        r.append(g)
        r.append(o)
        r.append(c)
        return r
    elif mode == 1:
        # rls
        x0 = 0.0
        x1 = 0.0
        p00 = 10000.0
        p01 = 0.0
        p11 = 10000.0
        for i in range(0, len(a)):
            if b[i] == -999:
                continue
            h = a[i]
            q0 = p00 * h + p01
            q1 = p01 * h + p11
            den = lam + h * q0 + q1
            k0 = q0 / den
            k1 = q1 / den
            e = b[i] - (x0 * h + x1)
            x0 = x0 + k0 * e
            x1 = x1 + k1 * e
            p00n = (p00 - k0 * q0) / lam
            p01n = (p01 - k0 * q1) / lam
            p11n = (p11 - k1 * q1) / lam
            p00 = p00n
            p01 = p01n
            p11 = p11n
            if n > 0:
                if i % n == 0:
                    r.append([i, x0, x1])
        lastgain = x0
        if n > 0:
            return r
        else:
            return [x0, x1, len(a)]
    elif mode == 2:
        # volt -> kPa
        g = a[0]
        o = a[1]
        for i in range(0, len(b)):
            if b[i] == -999:
                r.append(float("nan"))
            else:
                t = (b[i] - o) / g
                if t < 0:
                    t = 0.0
                r.append(round(t, 2))
        return r
    elif mode == 3:
        # moving avg of voltage
        w = n
        if w == 0:
            w = 5
        for i in range(0, len(b)):
            s = 0.0
            c = 0
            for j in range(i - w + 1, i + 1):
                if j >= 0:
                    if b[j] != -999:
                        s = s + b[j]
                        c = c + 1
            if c == 0:
                r.append(r[-1] if len(r) > 0 else 0.0)
            else:
                r.append(s / c)
        return r
    else:
        flag = 1
        return -1


def addrec(name, val, store=DATA):
    store.append((name, val))
    if len(store) > 100:
        store.pop(0)
    return len(store)


def stat(v):
    n = 0
    m = 0.0
    M = 0.0
    for q in v:
        if q == -999:
            continue
        n = n + 1
        dd = q - m
        m = m + dd / n
        M = M + dd * (q - m)
    if n < 2:
        return (m, 0.0)
    return (m, math.sqrt(M / (n - 1)))


def report(a, b):
    z = proc(a, b, 0)
    if z == None:
        return "NO FIT"
    zz = proc([z[0], z[1]], b, 2)
    e = []
    for i in range(0, len(zz)):
        if zz[i] == zz[i]:
            e.append(zz[i] - a[i])
    s = stat(e)
    txt = "GAIN %.5f OFFSET %.4f N %d" % (z[0], z[1], z[2])
    txt = txt + " ERR %.3f +- %.3f" % (s[0], s[1])
    if abs(z[0] - 0.04) > 0.002:
        txt = txt + " *CHECK*"
    addrec("report", txt)
    return txt


def simdata(n, seed=1, bad=0):
    rs = np.random.RandomState(seed)
    a = []
    b = []
    for i in range(0, n):
        pp = 5.0 * rs.randint(0, 21)
        vv = 0.04 * pp + 0.5 + 0.02 * rs.randn()
        if bad > 0:
            if rs.rand() < bad:
                vv = -999
        a.append(pp)
        b.append(vv)
    return a, b
