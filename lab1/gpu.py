# gpu_f1_f4_fixed.py
"""
GPU-accelerated version for computing and plotting F1–F4 interval functionals:
- F1: simple Jaccard of intervals
- F2: mode-based
- F3: median Kreinovich
- F4: median Prolubnikov

Each functional gets its own window with two separate plots: shift a and scale t.
"""

import struct
import time
import numpy as np
import matplotlib.pyplot as plt

try:
    import cupy as cp
    xp = cp
    on_gpu = True
    print("Using CuPy (GPU).")
except ImportError:
    xp = np
    on_gpu = False
    print("CuPy not available — falling back to NumPy (CPU).")

import intvalpy as ip
ip.precision.extendedPrecisionQ = False

RAD = 2**(-14)
GRID_POINTS = 200
BATCH = 32
GOLDEN_EPS = 1e-3

# ----------------------------
# Read BIN
# ----------------------------
def read_thomson_bin(path):
    with open(path,'rb') as f:
        header = f.read(256)
        side, mode, frame_count = struct.unpack('<BBH', header[:4])
        print(f"Side={side}, Mode={mode}, Frames={frame_count}")
        frames = []
        point_dtype = np.dtype('<8H')
        for _ in range(frame_count):
            frame_header = f.read(16)
            if len(frame_header) < 16: break
            raw = np.frombuffer(f.read(1024*16), dtype=point_dtype)
            frames.append(raw)
    frames = np.array(frames)
    volts = frames/16384.0 - 0.5
    return volts

# ----------------------------
# Interval conversions
# ----------------------------
def scalar_to_interval(x, rad):
    return ip.Interval(x-rad, x+rad)
scalar_to_interval_vec = np.vectorize(scalar_to_interval)

def get_avg(data):
    return np.mean(data, axis=0)

# ----------------------------
# Interval functionals
# ----------------------------
def union_intervals(x, y):
    a = min(float(x.a), float(y.a))
    b = max(float(x.b), float(y.b))
    return ip.Interval([a,b])

def are_intersection(x,y):
    res = ip.intersection(x,y)
    if np.isnan(res.a) and np.isnan(res.b): return False
    return True

def interval_mode(x):
    if x is None: return None
    edges = []
    for xi in x:
        edges.append(xi.a)
        edges.append(xi.b)
    edges = sorted(edges)
    Z = [ip.Interval(edges[i], edges[i+1]) for i in range(len(edges)-1)]
    mu = [sum(1 for xi in x if zi in xi) for zi in Z]
    max_mu = max(mu)
    K = [i for i, val in enumerate(mu) if val==max_mu]
    m = [Z[k] for k in K]
    merged = []
    curr = m[0]
    for nxt in m[1:]:
        if are_intersection(curr, nxt):
            curr = union_intervals(curr,nxt)
        else:
            merged.append(curr)
            curr = nxt
    merged.append(curr)
    return merged

def kreinovich_median(x):
    lowers = [float(el.a) for el in x]
    uppers = [float(el.b) for el in x]
    return ip.Interval([np.median(lowers), np.median(uppers)])

def prolubnikov_median(x):
    X = sorted(x, key=lambda t: (float(t.a)+float(t.b))/2)
    N = len(X)
    mid = N//2
    if N%2==1:
        return X[mid]
    else:
        a = (float(X[mid-1].a)+float(X[mid].a))/2
        b = (float(X[mid-1].b)+float(X[mid].b))/2
        return ip.Interval([a,b])

def jaccard_interval(x,y):
    a1,b1 = float(x.a), float(x.b)
    a2,b2 = float(y.a), float(y.b)
    inter = max(0.0, min(b1,b2)-max(a1,a2))
    union = max(b1,b2)-min(a1,a2)
    return 0.0 if union<=0 else inter/union

def coefficient_Jaccard(X,Y=None):
    if Y is None:
        lowers = [float(x.a) for x in X]
        uppers = [float(x.b) for x in X]
        inter = max(0.0, min(uppers)-max(lowers))
        union = max(uppers)-min(lowers)
        return 0.0 if union<=0 else inter/union
    return np.mean([jaccard_interval(x,y) for x,y in zip(X,Y)])

# ----------------------------
# Golden search
# ----------------------------
def golden(f,a,b,eps=GOLDEN_EPS):
    phi = (3 - np.sqrt(5))/2
    x1, x2 = a + phi*(b-a), b - phi*(b-a)
    f1, f2 = f(x1), f(x2)
    while abs(b-a)>eps:
        if f1<f2:
            a, x1, f1 = x1, x2, f2
            x2 = b - phi*(b-a)
            f2 = f(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = a + phi*(b-a)
            f1 = f(x1)
    return (a+b)/2

# ----------------------------
# Estimators for each functional
# ----------------------------
def est_a_func(a,X,Y, functional):
    Xs = [ip.Interval(x.a+a, x.b+a) for x in X]
    if functional=='mode': Xs = interval_mode(Xs)
    elif functional=='medianK': Xs = [kreinovich_median(Xs)]
    elif functional=='medianP': Xs = [prolubnikov_median(Xs)]
    return coefficient_Jaccard(Xs,Y)

def est_t_func(t,X,Y, functional):
    Xs = [ip.Interval(x.a*t, x.b*t) for x in X]
    if functional=='mode': Xs = interval_mode(Xs)
    elif functional=='medianK': Xs = [kreinovich_median(Xs)]
    elif functional=='medianP': Xs = [prolubnikov_median(Xs)]
    return coefficient_Jaccard(Xs,Y)

# ----------------------------
# Plotting
# ----------------------------
def plot_functional(name,X,Y, functional, bound_a_l, bound_a_r, bound_t_l, bound_t_r, n_points=GRID_POINTS):
    a_vals = np.linspace(bound_a_l, bound_a_r, n_points)
    t_vals = np.linspace(bound_t_l, bound_t_r, n_points)
    Fa = [est_a_func(a,X,Y,functional) for a in a_vals]
    Ft = [est_t_func(t,X,Y,functional) for t in t_vals]

    # Golden search for maxima
    a_opt = golden(lambda a: est_a_func(a,X,Y,functional), bound_a_l, bound_a_r)
    t_opt = golden(lambda t: est_t_func(t,X,Y,functional), bound_t_l, bound_t_r)
    val_a = est_a_func(a_opt,X,Y,functional)
    val_t = est_t_func(t_opt,X,Y,functional)
    print(f"{name}: a*={a_opt:.4f} (F={val_a:.4f}), t*={t_opt:.4f} (F={val_t:.4f})")

    fig, (ax_a, ax_t) = plt.subplots(1,2,figsize=(12,5))
    ax_a.plot(a_vals,Fa,label=f"{name}(a)"); ax_a.axvline(a_opt,color='red',linestyle='--'); ax_a.scatter(a_opt,val_a,color='red')
    ax_a.set_title(f"{name}(a) — максимум a*"); ax_a.set_xlabel("a"); ax_a.set_ylabel("Jaccard"); ax_a.grid(True); ax_a.legend()

    ax_t.plot(t_vals,Ft,label=f"{name}(t)"); ax_t.axvline(t_opt,color='red',linestyle='--'); ax_t.scatter(t_opt,val_t,color='red')
    ax_t.set_title(f"{name}(t) — максимум t*"); ax_t.set_xlabel("t"); ax_t.set_ylabel("Jaccard"); ax_t.grid(True); ax_t.legend()

    plt.tight_layout(); plt.show()

# ----------------------------
# Main
# ----------------------------
def main():
    fX = "-0.205_lvl_side_a_fast_data.bin"
    fY = "0.225_lvl_side_a_fast_data.bin"
    x_data = read_thomson_bin(fX)
    y_data = read_thomson_bin(fY)
    x_avg = get_avg(x_data).flatten()
    y_avg = get_avg(y_data).flatten()

    X = scalar_to_interval_vec(x_avg,RAD).flatten()
    Y = scalar_to_interval_vec(y_avg,RAD).flatten()

    bound_a_l = float(min([y.a for y in Y])) - float(max([x.b for x in X]))
    bound_a_r = float(max([y.b for y in Y])) - float(min([x.a for x in X]))
    bound_t_l = float(min([y.a for y in Y])) / float(max([x.b for x in X]))
    bound_t_r = float(max([y.b for y in Y])) / float(min([x.a for x in X]))
    print(f"Диапазон a: [{bound_a_l:.4f}, {bound_a_r:.4f}]")
    print(f"Диапазон t: [{bound_t_l:.4f}, {bound_t_r:.4f}]")

    functionals = [("F1","plain"),("F2","mode"),("F3","medianK"),("F4","medianP")]
    for name, func in functionals:
        plot_functional(name,X,Y,func,bound_a_l,bound_a_r,bound_t_l,bound_t_r)

if __name__=="__main__":
    main()
