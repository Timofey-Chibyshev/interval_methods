# gpu_f1_f4_final_gpu_fixed.py
"""
GPU-accelerated version of F1–F4 interval functionals (fixed).
- F1: pairwise mean Jaccard between corresponding intervals (как в intvalpy коде)
- F2: Jaccard(mode(X), mode(Y))  (mode via bin grid)
- F3: Jaccard(med_K(X), med_K(Y)) (медианы левых/правых концов)
- F4: Jaccard(med_P(X), med_P(Y)) (медиана Пролубникова: по midpoints)

Построение: для каждого функционала своё окно с двумя отдельными осями:
левое — F(a) (сдвиг), правое — F(t) (масштаб).
Вычисления векторизованы и работают на GPU через CuPy, когда он доступен.
"""

import struct, time
import numpy as np
import matplotlib.pyplot as plt

try:
    import cupy as cp
    xp = cp
    on_gpu = True
    print("Using GPU (CuPy).")
except Exception:
    xp = np
    on_gpu = False
    print("CuPy not available — using CPU (NumPy).")

NUM_BINS = 2048
GRID_POINTS = 200
RAD = 2**(-14)
BATCH = 32
GOLDEN_EPS = 1e-3

# ----------------------------
# Read BIN and convert to intervals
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
            if len(frame_header)<16: break
            raw = np.frombuffer(f.read(1024*16), dtype=point_dtype)
            frames.append(raw)
    frames = np.array(frames, dtype=np.float64)
    volts = frames / 16384.0 - 0.5
    return volts

def build_intervals(data):
    """Average frames, flatten and create intervals array shape (N,2). CPU (numpy)."""
    avg = data.mean(axis=0).flatten()
    intervals = np.stack([avg - RAD, avg + RAD], axis=1).astype(np.float64)
    return intervals

# ----------------------------
# Functional computations (xp can be numpy or cupy)
# ----------------------------
def mode_hull(intervals_xp, bin_edges_xp):
    """Return hull interval [left, right] where atom coverage is maximal (mode)."""
    lefts = intervals_xp[:, 0]
    rights = intervals_xp[:, 1]
    K = bin_edges_xp.size
    # searchsorted returns ints
    idx_start = xp.searchsorted(bin_edges_xp, lefts, side='left')
    idx_end   = xp.searchsorted(bin_edges_xp, rights, side='right')
    idx_start = xp.clip(idx_start, 0, K-1).astype(xp.int32)
    idx_end   = xp.clip(idx_end, 0, K-1).astype(xp.int32)
    cnt_start = xp.bincount(idx_start, minlength=K)
    cnt_end   = xp.bincount(idx_end,   minlength=K)
    deltas = cnt_start - cnt_end
    coverage = xp.cumsum(deltas)
    atom_cov = coverage[:-1]
    # If no coverage, return zero-interval
    max_cov = int(atom_cov.max())
    if max_cov <= 0:
        return xp.array([0.0, 0.0], dtype=xp.float64)
    idx_atoms = xp.where(atom_cov == max_cov)[0]
    left_edge = bin_edges_xp[idx_atoms[0]]
    right_edge = bin_edges_xp[idx_atoms[-1] + 1]
    return xp.array([left_edge, right_edge], dtype=xp.float64)

def medianK_hull(intervals_xp):
    left_med = xp.median(intervals_xp[:,0])
    right_med = xp.median(intervals_xp[:,1])
    return xp.array([left_med, right_med], dtype=xp.float64)

def medianP_hull(intervals_xp):
    # Sort by midpoint (a+b)/2 — important
    mids = (intervals_xp[:,0] + intervals_xp[:,1]) / 2.0
    order = xp.argsort(mids)
    sorted_intervals = intervals_xp[order]
    N = sorted_intervals.shape[0]
    if N % 2 == 1:
        return sorted_intervals[N//2]
    else:
        return (sorted_intervals[N//2 - 1] + sorted_intervals[N//2]) / 2.0

def pairwise_mean_jaccard(Xs, Y):
    """
    Vectorized pairwise Jaccard between corresponding intervals Xs and Y.
    Xs, Y are xp arrays shape (N,2). Returns scalar mean J.
    """
    a1 = Xs[:,0]; b1 = Xs[:,1]
    a2 = Y[:,0]; b2 = Y[:,1]
    inter = xp.maximum(0.0, xp.minimum(b1, b2) - xp.maximum(a1, a2))
    union = xp.maximum(b1, b2) - xp.minimum(a1, a2)
    # avoid division by zero: if union<=0 -> J=0
    safe = union > 0
    J_vals = xp.where(safe, inter / union, 0.0)
    return float(xp.mean(J_vals))

def hull_jaccard(hullX, hullY):
    l1, r1 = float(hullX[0]), float(hullX[1])
    l2, r2 = float(hullY[0]), float(hullY[1])
    inter = max(0.0, min(r1, r2) - max(l1, l2))
    union = max(r1, r2) - min(l1, l2)
    return 0.0 if union <= 0 else inter / union

# ----------------------------
# Wrapper to compute J for a single shift/scale value (vectorized on xp)
# ----------------------------
def evaluate_batch(shifts_xp, X_xp, Y_xp, functional, mode='shift', bin_edges_xp=None):
    """
    shifts_xp: 1D xp array of values
    X_xp, Y_xp: xp arrays shape (N,2)
    functional: 'pairwise', 'mode', 'medianK', 'medianP'
    mode: 'shift' or 'scale'
    Returns xp array of J values shape (len(shifts_xp),)
    """
    B = int(shifts_xp.size)
    Js = xp.empty(B, dtype=xp.float64)
    lefts = X_xp[:,0]; rights = X_xp[:,1]

    # Precompute hull(Y) if needed (for hull-based functionals)
    if functional != 'pairwise':
        hullY = None
        # hull for Y is independent of a/t (we use original Y)
        hullY = None  # compute once outside by caller for efficiency
    # process in Python loop over batch (B small, heavy ops on GPU)
    for i in range(B):
        val = float(shifts_xp[i])
        if mode == 'shift':
            lefts_shift = lefts + val
            rights_shift = rights + val
        elif mode == 'scale':
            a_vals = lefts * val
            b_vals = rights * val
            lefts_shift = xp.minimum(a_vals, b_vals)
            rights_shift = xp.maximum(a_vals, b_vals)
        else:
            raise ValueError("mode must be 'shift' or 'scale'")

        Xs = xp.stack([lefts_shift, rights_shift], axis=1)

        if functional == 'pairwise':
            # compute vectorized pairwise J between Xs and Y_xp
            Js[i] = pairwise_mean_jaccard(Xs, Y_xp)
        else:
            # compute hull for Xs and Y once per batch entry and compare with hullY (which should be passed separately)
            if functional == 'mode':
                hullX = mode_hull(Xs, bin_edges_xp)
            elif functional == 'medianK':
                hullX = medianK_hull(Xs)
            elif functional == 'medianP':
                hullX = medianP_hull(Xs)
            else:
                raise ValueError("Unknown functional")
            # hullY must be provided by caller; here we will expect the caller to pass computed hullY via parameter hack:
            # To keep signature simple, we will compute hullY for Y outside and pass it as global var below.
            # But to be safe, we'll compute hullY from original Y_xp here as well:
            if functional == 'mode':
                hullY_local = mode_hull(Y_xp, bin_edges_xp)
            elif functional == 'medianK':
                hullY_local = medianK_hull(Y_xp)
            elif functional == 'medianP':
                hullY_local = medianP_hull(Y_xp)
            else:
                hullY_local = pairwise(Y_xp)
            Js[i] = hull_jaccard(hullX, hullY_local)
    return Js

# ----------------------------
# Golden search (uses Python floats / xp scalars)
# ----------------------------
def golden(f, left, right, eps=GOLDEN_EPS):
    # f must accept scalar and return scalar (float or xp scalar convertible to float)
    phi = (3 - np.sqrt(5)) / 2.0
    x1 = left + phi * (right - left)
    x2 = right - phi * (right - left)
    f1 = float(f(x1)); f2 = float(f(x2))
    while abs(right - left) > eps:
        if f1 < f2:
            left, x1, f1 = x1, x2, f2
            x2 = right - phi * (right - left)
            f2 = float(f(x2))
        else:
            right, x2, f2 = x2, x1, f1
            x1 = left + phi * (right - left)
            f1 = float(f(x1))
    return (left + right) / 2.0

# ----------------------------
# Plot functional (per functional window)
# ----------------------------
def plot_functional(name, X_xp, Y_xp, functional, bin_edges_xp,
                    bound_a_l, bound_a_r, bound_t_l, bound_t_r, n_points=GRID_POINTS):
    # Build arrays on xp
    a_vals_xp = xp.linspace(bound_a_l, bound_a_r, n_points)
    t_vals_xp = xp.linspace(bound_t_l, bound_t_r, n_points)

    # Evaluate F(a) and F(t)
    Fa_xp = evaluate_batch(a_vals_xp, X_xp, Y_xp, functional, mode='shift', bin_edges_xp=bin_edges_xp)
    Ft_xp = evaluate_batch(t_vals_xp, X_xp, Y_xp, functional, mode='scale', bin_edges_xp=bin_edges_xp)

    # Find maxima using golden search (scalar f wrappers)
    def f_a_scalar(a):
        # evaluate single a on GPU by wrapping evaluate_batch
        return float(evaluate_batch(xp.array([a], dtype=xp.float64), X_xp, Y_xp, functional,
                                    mode='shift', bin_edges_xp=bin_edges_xp)[0])
    def f_t_scalar(t):
        return float(evaluate_batch(xp.array([t], dtype=xp.float64), X_xp, Y_xp, functional,
                                    mode='scale', bin_edges_xp=bin_edges_xp)[0])

    a_opt = golden(f_a_scalar, bound_a_l, bound_a_r, eps=GOLDEN_EPS)
    t_opt = golden(f_t_scalar, bound_t_l, bound_t_r, eps=GOLDEN_EPS)
    val_a = f_a_scalar(a_opt)
    val_t = f_t_scalar(t_opt)

    # Convert to NumPy for plotting
    if on_gpu:
        a_vals = cp.asnumpy(a_vals_xp); t_vals = cp.asnumpy(t_vals_xp)
        Fa = cp.asnumpy(Fa_xp); Ft = cp.asnumpy(Ft_xp)
    else:
        a_vals = a_vals_xp; t_vals = t_vals_xp
        Fa = Fa_xp; Ft = Ft_xp

    print(f"{name}: a*={a_opt:.6g} (F={val_a:.6g}), t*={t_opt:.6g} (F={val_t:.6g})")

    # Plot in two separate axes (one figure)
    fig, (ax_a, ax_t) = plt.subplots(1,2,figsize=(12,5))
    ax_a.plot(a_vals, Fa, label=f"{name}(a)")
    ax_a.axvline(a_opt, color='red', linestyle='--', label=f"a*={a_opt:.6g}")
    ax_a.scatter([a_opt], [val_a], color='red')
    ax_a.set_title(f"{name}(a) — максимум a*")
    ax_a.set_xlabel("a"); ax_a.set_ylabel("Jaccard"); ax_a.grid(True); ax_a.legend()

    ax_t.plot(t_vals, Ft, label=f"{name}(t)")
    ax_t.axvline(t_opt, color='red', linestyle='--', label=f"t*={t_opt:.6g}")
    ax_t.scatter([t_opt], [val_t], color='red')
    ax_t.set_title(f"{name}(t) — максимум t*")
    ax_t.set_xlabel("t"); ax_t.set_ylabel("Jaccard"); ax_t.grid(True); ax_t.legend()

    plt.tight_layout()
    plt.show()

# ----------------------------
# Main
# ----------------------------
def main():
    fX = "-0.205_lvl_side_a_fast_data.bin"
    fY = "0.225_lvl_side_a_fast_data.bin"

    x_data = read_thomson_bin(fX)
    y_data = read_thomson_bin(fY)

    X_cpu = build_intervals(x_data)   # numpy array (N,2)
    Y_cpu = build_intervals(y_data)   # numpy array (N,2)

    # Move to GPU if available
    if on_gpu:
        X = cp.asarray(X_cpu)
        Y = cp.asarray(Y_cpu)
    else:
        X = X_cpu; Y = Y_cpu

    # bin edges for mode (on xp)
    global_min = float(min(float(X_cpu[:,0].min()), float(Y_cpu[:,0].min())))
    global_max = float(max(float(X_cpu[:,1].max()), float(Y_cpu[:,1].max())))
    margin = max(1e-12, (global_max - global_min) * 1e-6)
    bin_edges_xp = xp.linspace(global_min - margin, global_max + margin, NUM_BINS + 1, dtype=xp.float64)

    bound_a_l = float(float(Y_cpu[:,0].min()) - float(X_cpu[:,1].max()))
    bound_a_r = float(float(Y_cpu[:,1].max()) - float(X_cpu[:,0].min()))
    bound_t_l = float(float(Y_cpu[:,0].min()) / float(X_cpu[:,1].max()))
    bound_t_r = float(float(Y_cpu[:,1].max()) / float(X_cpu[:,0].min()))
    print(f"\nДиапазон a: [{bound_a_l:.6g}, {bound_a_r:.6g}]")
    print(f"Диапазон t: [{bound_t_l:.6g}, {bound_t_r:.6g}]\n")

    # Functionals: name and key
    functionals = [("F1", "pairwise"), ("F2", "mode"), ("F3", "medianK"), ("F4", "medianP")]

    for name, func in functionals:
        plot_functional(name, X, Y, func, bin_edges_xp, bound_a_l, bound_a_r, bound_t_l, bound_t_r, n_points=GRID_POINTS)

if __name__ == "__main__":
    main()
