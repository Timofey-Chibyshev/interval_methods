import numpy as np
import struct
import intvalpy as ip
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

ip.precision.extendedPrecisionQ = False

# ============================================================
# 1. ЧТЕНИЕ ДАННЫХ
# ============================================================

def read_thomson_bin(path):
    with open(path, 'rb') as f:
        header = f.read(256)
        side, mode, frame_count = struct.unpack('<BBH', header[:4])
        print(f"Side={side}, Mode={mode}, Frames={frame_count}")

        frames = []
        point_dtype = np.dtype('<8H')

        for _ in range(frame_count):
            frame_header_data = f.read(16)
            if len(frame_header_data) < 16:
                break
            stop_point, timestamp = struct.unpack('<HL', frame_header_data[:6])
            frame_data = np.frombuffer(f.read(1024*16), dtype=point_dtype)
            frames.append(frame_data)

    frames = np.array(frames)
    volts = frames / 16384.0 - 0.5
    return volts


# ============================================================
# 2. УТИЛИТЫ ДЛЯ ИНТЕРВАЛОВ
# ============================================================

def are_intersection(x, y):
    res = ip.intersection(x, y)
    return not (np.isnan(res.a) and np.isnan(res.b))

def union_intervals(x, y):
    return ip.Interval([min(float(x.a), float(y.a)),
                        max(float(x.b), float(y.b))])


# --------- оптимизированный interval_mode ----------
def interval_mode(intervals):
    if intervals is None or len(intervals) == 0:
        return None

    edges = []
    for iv in intervals:
        edges.append(float(iv.a))
        edges.append(float(iv.b))

    edges = sorted(edges)
    Z = [ip.Interval(edges[i], edges[i+1]) for i in range(len(edges)-1)]

    mu = [sum((z_i.a >= iv.a and z_i.b <= iv.b) for iv in intervals) for z_i in Z]
    max_mu = max(mu)

    selected = [Z[i] for i in range(len(Z)) if mu[i] == max_mu]

    merged = []
    current = selected[0]

    for nxt in selected[1:]:
        if are_intersection(current, nxt):
            current = union_intervals(current, nxt)
        else:
            merged.append(current)
            current = nxt

    merged.append(current)
    return merged


# ============================================================
# 3. ЯККАРД
# ============================================================

def jaccard_interval(x, y):
    a1, b1 = float(x.a), float(x.b)
    a2, b2 = float(y.a), float(y.b)
    numerator = min(b1, b2) - max(a1, a2)
    denominator = max(b1, b2) - min(a1, a2)
    return numerator / denominator

def jaccard_sets(X, Y):
    return np.array([jaccard_interval(x, y) for x, y in zip(X, Y)])

def coefficient_Jaccard(X, Y):
    return jaccard_sets(X, Y)


# ============================================================
# 4. МЕТОД ЗОЛОТОГО СЕЧЕНИЯ
# ============================================================

def golden(f, a, b, eps=1e-4):
    phi = (3 - np.sqrt(5)) / 2
    x1 = a + phi * (b - a)
    x2 = b - phi * (b - a)
    f1 = f(x1)
    f2 = f(x2)

    while abs(b - a) > eps:
        if f1 < f2:  # ищем максимум
            a, x1, f1 = x1, x2, f2
            x2 = b - phi * (b - a)
            f2 = f(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = a + phi * (b - a)
            f1 = f(x1)

    return (a + b) / 2


# ============================================================
# 5. ФУНКЦИОНАЛ F2 (mode)
# ============================================================

# глобальные объекты для multiprocessing
global_X = None
global_Y = None
global_modeY = None

def compute_mode_Y(Y):
    return interval_mode(Y)

def get_shift_mode(X, a):
    return interval_mode([iv + a for iv in X])

def get_scale_mode(X, t):
    return interval_mode([iv * t for iv in X])

def F2_a(a, X, Y):
    Xm = get_shift_mode(X, a)
    return np.mean(coefficient_Jaccard(Xm, global_modeY))

def F2_t(t, X, Y):
    Xm = get_scale_mode(X, t)
    return np.mean(coefficient_Jaccard(Xm, global_modeY))


# ========= ПАРАЛЛЕЛЬНЫЕ ОБОЛОЧКИ =============

def _F2_a_single(a):
    Xm = get_shift_mode(global_X, a)
    return float(np.mean(jaccard_sets(Xm, global_modeY)))

def _F2_t_single(t):
    Xm = get_scale_mode(global_X, t)
    return float(np.mean(jaccard_sets(Xm, global_modeY)))


# ============================================================
# 6. ПОСТРОЕНИЕ ГРАФИКОВ С РАСПАРАЛЛЕЛИВАНИЕМ
# ============================================================

def plot_F2(X, Y, bound_a_l, bound_a_r, bound_t_l, bound_t_r, n_points=200):
    global global_X, global_Y, global_modeY

    print("Оптимизация F2...")

    global_X = X
    global_Y = Y
    global_modeY = compute_mode_Y(Y)

    # Золотое сечение
    a_opt = golden(lambda a: F2_a(a, X, Y), bound_a_l, bound_a_r, 1e-3)
    t_opt = golden(lambda t: F2_t(t, X, Y), bound_t_l, bound_t_r, 1e-3)

    print(f"F2: a* = {a_opt:.4f}, t* = {t_opt:.4f}\n")

    a_values = np.linspace(bound_a_l, bound_a_r, n_points)
    t_values = np.linspace(bound_t_l, bound_t_r, n_points)

    print(f"Используем CPU ядер: {cpu_count()}\n")

    # F2(a)
    print("Параллельное вычисление F2(a)...")
    with Pool(cpu_count()) as pool:
        Fa = list(tqdm(pool.imap(_F2_a_single, a_values), total=n_points))

    # F2(t)
    print("Параллельное вычисление F2(t)...")
    with Pool(cpu_count()) as pool:
        Ft = list(tqdm(pool.imap(_F2_t_single, t_values), total=n_points))

    # --- Графики ---
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(a_values, Fa)
    plt.title("F2(a)")
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(t_values, Ft)
    plt.title("F2(t)")
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("F2.png", dpi=300)
    plt.close()

    print("\nГрафики сохранены в F2.png\n")


# ============================================================
# 7. ЗАГРУЗКА ДАННЫХ
# ============================================================

def scalar_to_interval(x, rad):
    return ip.Interval(x - rad, x + rad)

scalar_vec = np.vectorize(scalar_to_interval)

def get_avg(data):
    return np.mean(data, axis=0)

x_data = read_thomson_bin("-0.205_lvl_side_a_fast_data.bin")
y_data = read_thomson_bin("0.225_lvl_side_a_fast_data.bin")

rad = 2**(-14)

x_data = get_avg(x_data)
y_data = get_avg(y_data)

X = scalar_vec(x_data, rad).flatten()
Y = scalar_vec(y_data, rad).flatten()

# Границы
bound_a_l = float(np.min(Y).a) - float(np.max(X).b)
bound_a_r = float(np.max(Y).b) - float(np.min(X).a)

bound_t_l = float(np.min(Y).a) / float(np.max(X).b)
bound_t_r = float(np.max(Y).b) / float(np.min(X).a)

print(f"\nДиапазон a: [{bound_a_l:.4f}, {bound_a_r:.4f}]")
print(f"Диапазон t: [{bound_t_l:.4f}, {bound_t_r:.4f}]\n")

# ============================================================
# 8. СТАРТ F2
# ============================================================

plot_F2(X, Y, bound_a_l, bound_a_r, bound_t_l, bound_t_r)
