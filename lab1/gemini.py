import numpy as np
import struct
import intvalpy as ip
import matplotlib.pyplot as plt
import pandas as pd
import copy
import time 

# Настройка intvalpy
ip.precision.extendedPrecisionQ = False

# --- Вспомогательные функции (без изменений) ---

def read_thomson_bin(path):
    with open(path, 'rb') as f:
        header = f.read(256)
        side, mode, frame_count = struct.unpack('<BBH', header[:4])
        print(f"Side={side}, Mode={mode}, Frames={frame_count}")
        
        frames = []
        point_dtype = np.dtype('<H') 
        
        for _ in range(frame_count):
            frame_header_data = f.read(16)
            if len(frame_header_data) < 16:
                break
            frame_data = np.frombuffer(f.read(1024*16), dtype=point_dtype) 
            frames.append(frame_data)
    frames = np.array(frames)
    volts = frames / 16384.0 - 0.5
    # Возвращаем в структуре (frames, 1024*8)
    return volts

def union_intervals(x, y):
    a = min(float(x.a), float(y.a))
    b = max(float(x.b), float(y.b))
    return ip.Interval([a, b])

def are_intersection(x, y):
    res = ip.intersection(x, y)
    return not (np.isnan(res.a) and np.isnan(res.b))

def interval_mode(x):
    """ Оптимизированная интервальная мода (основной источник медлительности). """
    if x is None or len(x) == 0:
        return []
    
    # Преобразование в intvalpy array, если это список или одиночный ip.Interval, 
    # чтобы получить доступ к .a и .b
    if isinstance(x, list):
        # Если x - это список ip.Interval, преобразуем его в ArrayInterval для оптимизации
        x = ip.Interval([i.a for i in x], [i.b for i in x])

    # 1. Сортировка уникальных концевых точек
    edges = set(x.a) | set(x.b)
    edges = sorted(list(edges))
    
    # 2. Создание элементарных интервалов Z
    Z = [ip.Interval(edges[i], edges[i+1]) for i in range(len(edges) - 1) if edges[i] < edges[i+1]]

    if not Z:
        return []

    # 3. Вычисление частот пересечений (mu) - Оптимизировано
    X_a_arr = x.a
    X_b_arr = x.b
    mu = np.zeros(len(Z), dtype=int)
    
    # Логика: Z_i содержится в X_j (X_j.a <= Z_i.a И Z_i.b <= X_j.b)
    Z_a_arr = np.array([z_i.a for z_i in Z])
    Z_b_arr = np.array([z_i.b for z_i in Z])
    
    # Векторизованный подсчет: для каждого X_i, сколько Z_j он содержит
    for i in range(len(X_a_arr)):
        is_contained = (X_a_arr[i] <= Z_a_arr) & (Z_b_arr <= X_b_arr[i])
        mu += is_contained

    max_mu = np.max(mu)
    if max_mu == 0:
        return []
        
    # 4. Выбор интервалов с максимальной частотой
    M = [Z[k] for k in np.where(mu == max_mu)[0]]
    
    # 5. Объединение пересекающихся интервалов
    if not M:
        return []
        
    merged = []
    curr_int = M[0]
    for next_int in M[1:]:
        if are_intersection(curr_int, next_int):
            curr_int = union_intervals(curr_int, next_int)
        else:
            merged.append(curr_int)
            curr_int = next_int
    merged.append(curr_int)
    return merged

def kreinovich_median(x):
    lowers = x.a
    uppers = x.b
    med_lower = float(np.median(lowers))
    med_upper = float(np.median(uppers))
    return ip.Interval([med_lower, med_upper])

def prolubnikov_median(x):
    centers = (x.a + x.b) / 2
    sorted_indices = np.argsort(centers)
    X_sorted = x[sorted_indices]
    
    n = len(X_sorted)
    index_med = n // 2
    
    if n % 2 == 0:
        return (X_sorted[index_med - 1] + X_sorted[index_med]) / 2
    else:
        return X_sorted[index_med]

def jaccard_interval(x, y):
    # Векторизованный Жаккард для ip.ClassicalArithmetic (массивов или одиночных)
    a1, b1 = x.a, x.b
    a2, b2 = y.a, y.b
    
    numerator = np.minimum(b1, b2) - np.maximum(a1, a2)
    denominator = np.maximum(b1, b2) - np.minimum(a1, a2)
    
    result = np.divide(numerator, denominator, 
                        out=np.zeros_like(numerator, dtype=float), where=denominator != 0)
    
    # Clamp to [0, 1]
    result[denominator == 0] = 1.0    # Полное совпадение
    result[numerator < 0] = 0.0       # Нет пересечения
    return result

def coefficient_Jaccard(X, Y=None):
    
    # B.2: Моды (списки интервалов)
    if isinstance(X, list) and isinstance(Y, list):
        if not X or not Y: return 0.0
            
        # Объединение всех интервалов в один большой интервал (для F2)
        U_X = X[0]
        for i in range(1, len(X)): U_X = union_intervals(U_X, X[i])
        U_Y = Y[0]
        for i in range(1, len(Y)): U_Y = union_intervals(U_Y, Y[i])
            
        return jaccard_interval(U_X, U_Y).item()
    
    # B.1, B.3, B.4: Массивы или одиночные интервалы
    if Y is not None and hasattr(X, 'a') and hasattr(Y, 'a'):
        result = jaccard_interval(X, Y)
        
        # F1 (Arrays): возвращаем среднее значение по всем элементам
        if result.size > 1:
            return np.mean(result)
        # F3, F4 (Single Intervals): возвращаем единственный элемент
        else:
            return result.item()
    
    # Случай Jaccard Set (Y=None)
    if Y is None and hasattr(X, 'a'):
        lowers = X.a
        uppers = X.b
        numerator = np.min(uppers) - np.max(lowers)
        denominator = np.max(uppers) - np.min(lowers)
        return numerator / denominator
        
    raise TypeError(f"Неизвестный тип аргументов для coefficient_Jaccard: X={type(X)}, Y={type(Y)}")


def golden(f, a, b, eps=1e-3): 
    """ Метод золотого сечения для поиска МАКСИМУМА. """
    phi_max = (np.sqrt(5) - 1) / 2 # ~0.618, отношение для максимизации
    
    x1 = b - phi_max * (b - a)
    x2 = a + phi_max * (b - a)
    f1, f2 = f(x1), f(x2)
    
    while abs(b - a) > eps:
        # Улучшение: проверка на равенство нулю, чтобы избежать бесконечного цикла на константе
        if f1 == f2 and f1 == 0.0:
             # Если обе точки на нулевом плато, смещаем границы внутрь
             a = x1; b = x2
             x1 = b - phi_max * (b - a)
             x2 = a + phi_max * (b - a)
             f1, f2 = f(x1), f(x2)
             continue 

        if f1 < f2: 
            a, x1, f1 = x1, x2, f2
            x2 = a + phi_max * (b - a)
            f2 = f(x2)
        else: 
            b, x2, f2 = x2, x1, f1
            x1 = b - phi_max * (b - a)
            f1 = f(x1)
            
    return (a + b) / 2

# --- Функционалы F(s, X, Y) (без изменений) ---

def func_F(s, X, Y, s_type, F_type, statY=None):
    """ Обобщенный функционал для F1-F4. """
    
    # 1. Сдвиг/Умножение
    if s_type == 'a':
        X_s = X + s
    else: # 't'
        X_s = X * s

    # 2. Применение статистики и Жаккара
    if F_type == 'F1':
        # B.1: Поэлементное сравнение (F1). Среднее считается внутри coefficient_Jaccard.
        return coefficient_Jaccard(X_s, Y)
    
    else:
        # Применение статистики X
        if F_type == 'F2':
            statX_s = interval_mode(X_s)
        elif F_type == 'F3':
            statX_s = kreinovich_median(X_s)
        elif F_type == 'F4':
            statX_s = prolubnikov_median(X_s)
        else:
            raise ValueError("Неизвестный тип функционала")
            
        # Сравнение статистики X_s и предвычисленной статистики Y
        return coefficient_Jaccard(statX_s, statY)

# --- Обновленная функция для поиска и визуализации ---

def plot_functional_opt(name, X, Y, bound_a_l, bound_a_r, bound_t_l, bound_t_r, statY, 
                        n_points=200, eps_golden=1e-3):
    """
    Визуализирует функционалы F(a) и F(t) на дискретной сетке (для графика)
    и использует Метод Золотого Сечения для поиска максимума (для точности).
    """
    
    # Создание лямбда-функций для Golden (требует func(s) )
    func_a_golden = lambda a: func_F(a, X, Y, 'a', name, statY)
    func_t_golden = lambda t: func_F(t, X, Y, 't', name, statY)
    
    # 1. ПОИСК МАКСИМУМА (Метод Золотого Сечения)
    
    # --- Поиск a* ---
    start_time_opt_a = time.time()
    # 🛑 Используем локальные границы для поиска a*
    a_opt = golden(func_a_golden, bound_a_l, bound_a_r, eps=eps_golden)
    time_opt_a = time.time() - start_time_opt_a
    val_a = func_a_golden(a_opt)
    
    # --- Поиск t* ---
    start_time_opt_t = time.time()
    # 🛑 Используем локальные границы для поиска t*
    t_opt = golden(func_t_golden, bound_t_l, bound_t_r, eps=eps_golden)
    time_opt_t = time.time() - start_time_opt_t
    val_t = func_t_golden(t_opt)
    
    # --- Вывод результатов Золотого Сечения ---
    print(f"[{name}] a* = {a_opt:.5f} (F={val_a:.5f}), t* = {t_opt:.5f} (F={val_t:.5f})")
    print(f"[{name}] Время F(a): {time_opt_a:.2f} сек., Время F(t): {time_opt_t:.2f} сек.")
    
    # 2. ПОСТРОЕНИЕ ГРАФИКА (на сетке, чтобы отобразить функцию)
    
    a_values = np.linspace(bound_a_l, bound_a_r, n_points)
    t_values = np.linspace(bound_t_l, bound_t_r, n_points)
    
    # Вычисление на сетке (это может быть долго для F2)
    print(f"[{name}] Начинаю вычисление точек для графика...")
    Ji_a = [func_a_golden(a) for a in a_values]
    Ji_t = [func_t_golden(t) for t in t_values]
    print(f"[{name}] Точки для графика вычислены.")

    # --- Построение графиков ---
    
    plt.figure(figsize=(12, 5))

    # F(a)
    plt.subplot(1, 2, 1)
    plt.plot(a_values, Ji_a, label=f"{name}(a)", color='blue')
    plt.axvline(x=a_opt, color='red', linestyle='--', label=f"a* = {a_opt:.5f} (Golden)")
    plt.scatter(a_opt, val_a, color='red', zorder=5, s=50, label=f"F={val_a:.5f}")
    plt.title(f"{name}(a) — максимум a* (Golden)")
    plt.xlabel("a"); plt.ylabel("Jaccard $J_i$")
    plt.legend(); plt.grid(True)

    # F(t)
    plt.subplot(1, 2, 2)
    plt.plot(t_values, Ji_t, label=f"{name}(t)", color='green')
    plt.axvline(x=t_opt, color='red', linestyle='--', label=f"t* = {t_opt:.5f} (Golden)")
    plt.scatter(t_opt, val_t, color='red', zorder=5, s=50, label=f"F={val_t:.5f}")
    plt.title(f"{name}(t) — максимум t* (Golden)")
    plt.xlabel("t"); plt.ylabel("Jaccard $J_i$")
    plt.legend(); plt.grid(True)

    plt.tight_layout()
    plt.savefig(f"{name}.png", dpi=300)
    plt.close()
    
    return a_opt, val_a, t_opt, val_t

# --- Основной код выполнения ---

start_time = time.time()
print("Чтение и предварительная обработка данных...")
x_data = read_thomson_bin("-0.205_lvl_side_a_fast_data.bin")
y_data = read_thomson_bin("0.225_lvl_side_a_fast_data.bin")

def get_avg(data):
    return np.mean(data, axis=0) 

rad = 2 ** (-14)

x_data_avg = get_avg(x_data)
y_data_avg = get_avg(y_data)

X_lowers = x_data_avg - rad
X_uppers = x_data_avg + rad
Y_lowers = y_data_avg - rad
Y_uppers = y_data_avg + rad

X = ip.Interval(X_lowers, X_uppers)
Y = ip.Interval(Y_lowers, Y_uppers)

# Границы диапазона
min_Y_a = np.min(Y.a)
max_X_b = np.max(X.b)
max_Y_b = np.max(Y.b)
min_X_a = np.min(X.a)

# 🛑 Широкие/общие границы для F1
bound_a_wide_l = min_Y_a - max_X_b # ~0.3217
bound_a_wide_r = max_Y_b - min_X_a # ~0.3705
bound_t_wide_l = -1.0404 
bound_t_wide_r = -1.0154

# 🛑 Узкие границы, центрированные на ожидаемом пике (~0.346) для F2, F3, F4
bound_a_narrow_l = 0.343
bound_a_narrow_r = 0.345
bound_t_narrow_l = -1.0280 
bound_t_narrow_r = -1.0276

print(f"\nОбщий диапазон для a: [{bound_a_wide_l:.4f}, {bound_a_wide_r:.4f}]")
print(f"Узкий диапазон для a: [{bound_a_narrow_l:.4f}, {bound_a_narrow_r:.4f}]")
print(f"Узкий диапазон для t: [{bound_t_narrow_l:.4f}, {bound_t_narrow_r:.4f}]")


# 2. Предварительные вычисления (для B.2, B.3, B.4)
print("\nПредварительное вычисление констант для Y...")
modeY = interval_mode(Y)
medKY = kreinovich_median(Y)
medPY = prolubnikov_median(Y)
print("Константы для Y вычислены.")

# 3. Визуализация и поиск максимума (C)

results = {}
n_points_plot = 200 
eps_golden_opt = 1e-6 

# B.1: F1 = Ji(X+a, Y) -> Используем широкий диапазон
print("\n--- B.1: F1 = Ji(X+s, Y) ---")
a_opt, val_a, t_opt, val_t = plot_functional_opt("F1",
    X=X, Y=Y, bound_a_l=bound_a_wide_l, bound_a_r=bound_a_wide_r, bound_t_l=bound_t_wide_l, bound_t_r=bound_t_wide_r, statY=Y, 
    n_points=n_points_plot, eps_golden=eps_golden_opt
)
results['F1'] = {'a': a_opt, 'Fa': val_a, 't': t_opt, 'Ft': val_t}


# B.2: F2 = Ji(mode(X+a), mode(Y)) -> Используем узкий диапазон
print("\n--- B.2: F2 = Ji(mode(X+s), mode(Y)) ---")
a_opt, val_a, t_opt, val_t = plot_functional_opt("F2",
    X=X, Y=Y, bound_a_l=bound_a_narrow_l, bound_a_r=bound_a_narrow_r, bound_t_l=bound_t_narrow_l, bound_t_r=bound_t_narrow_r, statY=modeY, 
    n_points=n_points_plot, eps_golden=eps_golden_opt
)
results['F2'] = {'a': a_opt, 'Fa': val_a, 't': t_opt, 'Ft': val_t}


# B.3: F3 = Ji(medK(X+a), medK(Y)) -> Используем узкий диапазон
print("\n--- B.3: F3 = Ji(medK(X+s), medK(Y)) ---")
a_opt, val_a, t_opt, val_t = plot_functional_opt("F3",
    X=X, Y=Y, bound_a_l=bound_a_narrow_l, bound_a_r=bound_a_narrow_r, bound_t_l=bound_t_narrow_l, bound_t_r=bound_t_narrow_r, statY=medKY, 
    n_points=n_points_plot, eps_golden=eps_golden_opt
)
results['F3'] = {'a': a_opt, 'Fa': val_a, 't': t_opt, 'Ft': val_t}


# B.4: F4 = Ji(medP(X+a), medP(Y)) -> Используем узкий диапазон
print("\n--- B.4: F4 = Ji(medP(X+s), medP(Y)) ---")
a_opt, val_a, t_opt, val_t = plot_functional_opt("F4",
    X=X, Y=Y, bound_a_l=bound_a_narrow_l, bound_a_r=bound_a_narrow_r, bound_t_l=bound_t_narrow_l, bound_t_r=bound_t_narrow_r, statY=medPY, 
    n_points=n_points_plot, eps_golden=eps_golden_opt
)
results['F4'] = {'a': a_opt, 'Fa': val_a, 't': t_opt, 'Ft': val_t}

end_time = time.time()
print(f"\nОбщее время выполнения: {end_time - start_time:.2f} сек.")

# 4. Сравнение результатов (D)
print("\n## 📊 Сравнение Полученных Результатов (D)")
results_df = pd.DataFrame.from_dict(results, orient='index')
results_df.index.name = 'Функционал'
results_df.columns = ['a*', 'F(a*)', 't*', 'F(t*)']
print(results_df.to_markdown(floatfmt=".5f"))
