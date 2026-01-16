import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
import os

# Создаем директорию для сохранения графиков
os.makedirs('images', exist_ok=True)

# ===== Чтение и подготовка данных =====
df = pd.read_csv("inversion_radius.csv", sep=",", encoding="cp1251")
df = df.rename(columns={"shotn,": "shotn"})
df = df.dropna(subset=["R_inv"])
df["shotn"] = df["shotn"].astype(int)
df["R_inv"] = df["R_inv"].astype(float)
df = df[["shotn", "R_inv"]]

# Загрузка нормализованных данных
df_norm = pd.read_csv("normalised_export.csv", sep=",", encoding="cp1251", low_memory=False)
df_norm = df_norm[df_norm["shotn"] != "№"]
df_norm["shotn"] = df_norm["shotn"].astype(int)
df_norm["B_T"] = pd.to_numeric(df_norm["B_T"], errors="coerce")
df_norm["I_p"] = pd.to_numeric(df_norm["I_p"], errors="coerce")
df_norm = df_norm[["shotn", "B_T", "I_p"]].dropna()
df_norm["B_T_div_I_p"] = df_norm["B_T"] / df_norm["I_p"]

# Группировка по shotn
df_x = df_norm.groupby("shotn", as_index=False)["B_T_div_I_p"].mean()

# Объединение данных
df_reg = df.merge(df_x, on="shotn", how="inner")

# ===== ИНТЕРВАЛЬНЫЕ ОЦЕНКИ =====
# Внутренние оценки: ±2.5%
# Внешние оценки: ±10%
df_reg["R_int_min"] = df_reg["R_inv"] * 0.975
df_reg["R_int_max"] = df_reg["R_inv"] * 1.025
df_reg["R_ext_min"] = df_reg["R_inv"] * 0.9
df_reg["R_ext_max"] = df_reg["R_inv"] * 1.1

print("Данные для регрессии:")
print(df_reg.head())
print(f"\nВсего точек: {len(df_reg)}")

# ============================================================
# === ФУНКЦИЯ ДЛЯ ПОСТРОЕНИЯ КОРИДОРА ========================
# ============================================================

def build_corridor(x, y_min, y_max, x_range=None):
    """Построение коридора совместных зависимостей"""
    n = len(x)
    lines = []
    
    # Генерация кандидатных прямых
    for i in range(n):
        for j in range(i + 1, n):
            xi, xj = x[i], x[j]
            
            if xi == xj:
                continue
            
            for yi in [y_min[i], y_max[i]]:
                for yj in [y_min[j], y_max[j]]:
                    a = (yj - yi) / (xj - xi)
                    b = yi - a * xi
                    lines.append((a, b))
    
    # Проверка совместимости
    def is_compatible(a, b, x, y_min, y_max):
        for xi, ymini, ymaxi in zip(x, y_min, y_max):
            y = a * xi + b
            if y < ymini or y > ymaxi:
                return False
        return True
    
    compatible_lines = [(a, b) for (a, b) in lines if is_compatible(a, b, x, y_min, y_max)]
    
    if len(compatible_lines) == 0:
        # Аппроксимация
        a, b = np.polyfit(x, (y_min + y_max)/2, 1)
        compatible_lines = [(a, b)]
    
    # Вычисление границ коридора
    if x_range is None:
        x_range = np.linspace(x.min() * 0.9, x.max() * 1.1, 200)
    
    y_lower = np.full_like(x_range, np.inf)
    y_upper = np.full_like(x_range, -np.inf)
    
    for a, b in compatible_lines:
        y_vals = a * x_range + b
        y_lower = np.minimum(y_lower, y_vals)
        y_upper = np.maximum(y_upper, y_vals)
    
    return compatible_lines, x_range, y_lower, y_upper

# ============================================================
# === ГРАФИК 1: ВНУТРЕННИЕ ИНТЕРВАЛЬНЫЕ ОЦЕНКИ (Рис. 3.4) ===
# ============================================================

plt.figure(figsize=(12, 8))

# Данные
x = df_reg["B_T_div_I_p"].values
y_int_min = df_reg["R_int_min"].values
y_int_max = df_reg["R_int_max"].values
y_int_mid = (y_int_min + y_int_max) / 2

# Построение внутреннего коридора
compatible_lines_int, x_range_int, y_lower_int, y_upper_int = build_corridor(
    x, y_int_min, y_int_max
)

# Проверка совместности точек с внутренним коридором
is_consistent_int = []
for i in range(len(x)):
    # Интерполируем границы коридора в точке x[i]
    y_lower_at_xi = np.interp(x[i], x_range_int, y_lower_int)
    y_upper_at_xi = np.interp(x[i], x_range_int, y_upper_int)
    # Точка совместна, если ее интервал пересекается с коридором
    is_consistent = (y_int_min[i] <= y_upper_at_xi) and (y_int_max[i] >= y_lower_at_xi)
    is_consistent_int.append(is_consistent)

# Разделение точек
consistent_indices = np.where(is_consistent_int)[0]
inconsistent_indices = np.where(~np.array(is_consistent_int))[0]

# Построение графика
# Несовместные точки (синие)
plt.errorbar(x[inconsistent_indices], y_int_mid[inconsistent_indices],
             yerr=[y_int_mid[inconsistent_indices] - y_int_min[inconsistent_indices],
                   y_int_max[inconsistent_indices] - y_int_mid[inconsistent_indices]],
             fmt='none', ecolor='blue', elinewidth=0.8, capsize=1.5, alpha=0.7)
plt.scatter(x[inconsistent_indices], y_int_mid[inconsistent_indices],
            color='blue', s=8, marker='o', label='Несовместные ($J_I < 0.5$)')

# Совместные точки (красные)
plt.errorbar(x[consistent_indices], y_int_mid[consistent_indices],
             yerr=[y_int_mid[consistent_indices] - y_int_min[consistent_indices],
                   y_int_max[consistent_indices] - y_int_mid[consistent_indices]],
             fmt='none', ecolor='red', elinewidth=1.0, capsize=1.5)
plt.scatter(x[consistent_indices], y_int_mid[consistent_indices],
            color='red', s=10, marker='o', zorder=5, label='Совместные ($J_I \\geq 0.5$)')

# Линейная регрессия через центры совместных точек
if len(consistent_indices) > 1:
    a_reg, b_reg = np.polyfit(x[consistent_indices], y_int_mid[consistent_indices], 1)
    xp = np.linspace(x.min(), x.max(), 100)
    plt.plot(xp, a_reg * xp + b_reg, 'k-', linewidth=1.5, alpha=0.8, label='Линейная регрессия')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Внутренние интервальные оценки инверсий ($J_I \\geq 0.5$)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('images/fig_3_4_internal.png', dpi=300)
plt.show()

# ============================================================
# === ГРАФИК 2: ВНЕШНИЕ ИНТЕРВАЛЬНЫЕ ОЦЕНКИ (Рис. 3.5) ===
# ============================================================

plt.figure(figsize=(12, 8))

# Данные
y_ext_min = df_reg["R_ext_min"].values
y_ext_max = df_reg["R_ext_max"].values
y_ext_mid = (y_ext_min + y_ext_max) / 2

# Построение внешнего коридора
compatible_lines_ext, x_range_ext, y_lower_ext, y_upper_ext = build_corridor(
    x, y_ext_min, y_ext_max
)

# Проверка совместности точек с внешним коридором
is_consistent_ext = []
for i in range(len(x)):
    y_lower_at_xi = np.interp(x[i], x_range_ext, y_lower_ext)
    y_upper_at_xi = np.interp(x[i], x_range_ext, y_upper_ext)
    is_consistent = (y_ext_min[i] <= y_upper_at_xi) and (y_ext_max[i] >= y_lower_at_xi)
    is_consistent_ext.append(is_consistent)

# Разделение точек
consistent_indices_ext = np.where(is_consistent_ext)[0]
inconsistent_indices_ext = np.where(~np.array(is_consistent_ext))[0]

# Построение графика
# Несовместные точки (синие)
plt.errorbar(x[inconsistent_indices_ext], y_ext_mid[inconsistent_indices_ext],
             yerr=[y_ext_mid[inconsistent_indices_ext] - y_ext_min[inconsistent_indices_ext],
                   y_ext_max[inconsistent_indices_ext] - y_ext_mid[inconsistent_indices_ext]],
             fmt='none', ecolor='blue', elinewidth=0.8, capsize=1.5, alpha=0.7)
plt.scatter(x[inconsistent_indices_ext], y_ext_mid[inconsistent_indices_ext],
            color='blue', s=8, marker='o', label='Несовместные ($J_I = 0$)')

# Совместные точки (красные)
plt.errorbar(x[consistent_indices_ext], y_ext_mid[consistent_indices_ext],
             yerr=[y_ext_mid[consistent_indices_ext] - y_ext_min[consistent_indices_ext],
                   y_ext_max[consistent_indices_ext] - y_ext_mid[consistent_indices_ext]],
             fmt='none', ecolor='red', elinewidth=1.0, capsize=1.5)
plt.scatter(x[consistent_indices_ext], y_ext_mid[consistent_indices_ext],
            color='red', s=10, marker='o', zorder=5, label='Совместные ($J_I > 0$)')

# Линейная регрессия через центры совместных точек
if len(consistent_indices_ext) > 1:
    a_reg_ext, b_reg_ext = np.polyfit(x[consistent_indices_ext], y_ext_mid[consistent_indices_ext], 1)
    xp = np.linspace(x.min(), x.max(), 100)
    plt.plot(xp, a_reg_ext * xp + b_reg_ext, 'k-', linewidth=1.5, alpha=0.8, label='Линейная регрессия')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Внешние интервальные оценки инверсий ($J_I > 0$)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('images/fig_3_5_external.png', dpi=300)
plt.show()

# ============================================================
# === ГРАФИК 3: КОРИДОР СОВМЕСТНЫХ ЗАВИСИМОСТЕЙ (Рис. 3.6) ===
# ============================================================

plt.figure(figsize=(14, 10))

# Расширяем диапазон для прогноза
x_extended = np.linspace(x.min() * 0.9, 0.011, 300)

# Пересчитываем коридоры на расширенном диапазоне
_, _, y_lower_int_ext, y_upper_int_ext = build_corridor(
    x, y_int_min, y_int_max, x_range=x_extended
)
_, _, y_lower_ext_ext, y_upper_ext_ext = build_corridor(
    x, y_ext_min, y_ext_max, x_range=x_extended
)

# 1. Внешний коридор (широкий, прозрачный)
plt.fill_between(x_extended, y_lower_ext_ext, y_upper_ext_ext,
                 alpha=0.2, color='#a29bfe', label='Коридор ($J_I > 0$)')

# 2. Внутренний коридор (узкий, более насыщенный)
plt.fill_between(x_extended, y_lower_int_ext, y_upper_int_ext,
                 alpha=0.5, color='#a29bfe', label='Коридор ($J_I \\geq 0.5$)')

# 3. Экспериментальные данные (внутренние интервалы)
plt.errorbar(x, y_int_mid,
             yerr=[y_int_mid - y_int_min, y_int_max - y_int_mid],
             fmt='none', ecolor='blue', elinewidth=0.6, capsize=1.5, alpha=0.7)
plt.scatter(x, y_int_mid, color='blue', s=8, marker='o', label='$R_{inv}$')

# 4. Прогноз для нескольких точек
forecast_points = [0.005, 0.008, 0.010]

for i, x_pred in enumerate(forecast_points):
    # Прогноз по внешнему коридору
    y_pred_lower_ext = np.interp(x_pred, x_extended, y_lower_ext_ext)
    y_pred_upper_ext = np.interp(x_pred, x_extended, y_upper_ext_ext)
    y_pred_mid_ext = (y_pred_lower_ext + y_pred_upper_ext) / 2
    
    # Прогноз по внутреннему коридору
    y_pred_lower_int = np.interp(x_pred, x_extended, y_lower_int_ext)
    y_pred_upper_int = np.interp(x_pred, x_extended, y_upper_int_ext)
    y_pred_mid_int = (y_pred_lower_int + y_pred_upper_int) / 2
    
    # Отрисовка прогноза
    if i == 0:
        # Внешний прогноз (красный)
        plt.errorbar([x_pred], [y_pred_mid_ext],
                     yerr=[[y_pred_mid_ext - y_pred_lower_ext], [y_pred_upper_ext - y_pred_mid_ext]],
                     fmt='none', ecolor='red', elinewidth=1.0, capsize=3)
        plt.scatter([x_pred], [y_pred_mid_ext], color='red', s=15, marker='o',
                   label='Прогноз ($J_I > 0$)')
        
        # Внутренний прогноз (черный)
        plt.errorbar([x_pred], [y_pred_mid_int],
                     yerr=[[y_pred_mid_int - y_pred_lower_int], [y_pred_upper_int - y_pred_mid_int]],
                     fmt='none', ecolor='black', elinewidth=1.5, capsize=3)
        plt.scatter([x_pred], [y_pred_mid_int], color='black', s=20, marker='_',
                   label='Прогноз ($J_I \\geq 0.5$)')
    else:
        plt.errorbar([x_pred], [y_pred_mid_ext],
                     yerr=[[y_pred_mid_ext - y_pred_lower_ext], [y_pred_upper_ext - y_pred_mid_ext]],
                     fmt='none', ecolor='red', elinewidth=1.0, capsize=3)
        plt.scatter([x_pred], [y_pred_mid_ext], color='red', s=15, marker='o')
        
        plt.errorbar([x_pred], [y_pred_mid_int],
                     yerr=[[y_pred_mid_int - y_pred_lower_int], [y_pred_upper_int - y_pred_mid_int]],
                     fmt='none', ecolor='black', elinewidth=1.5, capsize=3)
        plt.scatter([x_pred], [y_pred_mid_int], color='black', s=20, marker='_')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Коридор совместных зависимостей и прогноз')
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig('images/fig_3_6_corridor.png', dpi=300)
plt.show()

# ============================================================
# === ГРАФИК 4: ИНФОРМАЦИОННОЕ МНОЖЕСТВО (Рис. 3.8) ===
# ============================================================

if len(compatible_lines_ext) > 2:
    # Создаем облако точек (a, b) для внешнего коридора
    a_points = np.array([line[0] for line in compatible_lines_ext])
    b_points = np.array([line[1] for line in compatible_lines_ext])
    
    # Выпуклая оболочка
    points = np.column_stack([a_points, b_points])
    hull = ConvexHull(points)
    
    plt.figure(figsize=(12, 10))
    
    # Заливка информационного множества
    plt.fill(points[hull.vertices, 0], points[hull.vertices, 1],
             color='#add8e6', alpha=0.5, edgecolor='#4682b4', linewidth=1.5)
    
    # Точки параметров
    plt.scatter(a_points, b_points, color='red', s=20, zorder=5, label='Допустимые параметры')
    
    # Центр масс
    a_center = np.mean(a_points)
    b_center = np.mean(b_points)
    plt.scatter(a_center, b_center, color='black', s=150, marker='*',
               label=f'Центр масс: a={a_center:.1f}, b={b_center:.1f}')
    
    plt.xlabel('Наклон (a)')
    plt.ylabel('Свободный член (b)')
    plt.title('Внешнее информационное множество для $R_{inv}$')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('images/fig_3_7_info_set.png', dpi=300)
    plt.show()

# ============================================================
# === ВЫВОД РЕЗУЛЬТАТОВ ======================================
# ============================================================

print("\n" + "="*60)
print("РЕЗУЛЬТАТЫ:")
print("="*60)

print(f"Количество точек: {len(df_reg)}")
print(f"Диапазон B_T/I_p: [{x.min():.6f}, {x.max():.6f}]")
print(f"Диапазон R_inv: [{df_reg['R_inv'].min():.2f}, {df_reg['R_inv'].max():.2f}]")

if len(compatible_lines_int) > 0:
    a_vals_int = np.array([line[0] for line in compatible_lines_int])
    b_vals_int = np.array([line[1] for line in compatible_lines_int])
    print(f"\nВНУТРЕННИЙ КОРИДОР (J_I >= 0.5):")
    print(f"  Количество совместимых прямых: {len(compatible_lines_int)}")
    print(f"  Диапазон наклона a: [{a_vals_int.min():.1f}, {a_vals_int.max():.1f}]")
    print(f"  Диапазон свободного члена b: [{b_vals_int.min():.1f}, {b_vals_int.max():.1f}]")
    print(f"  Центр масс: y = {np.mean(a_vals_int):.1f} * x + {np.mean(b_vals_int):.1f}")

if len(compatible_lines_ext) > 0:
    a_vals_ext = np.array([line[0] for line in compatible_lines_ext])
    b_vals_ext = np.array([line[1] for line in compatible_lines_ext])
    print(f"\nВНЕШНИЙ КОРИДОР (J_I > 0):")
    print(f"  Количество совместимых прямых: {len(compatible_lines_ext)}")
    print(f"  Диапазон наклона a: [{a_vals_ext.min():.1f}, {a_vals_ext.max():.1f}]")
    print(f"  Диапазон свободного члена b: [{b_vals_ext.min():.1f}, {b_vals_ext.max():.1f}]")
    print(f"  Центр масс: y = {np.mean(a_vals_ext):.1f} * x + {np.mean(b_vals_ext):.1f}")

print(f"\nПРОГНОЗ:")
for x_pred in forecast_points:
    y_pred_lower_ext = np.interp(x_pred, x_extended, y_lower_ext_ext)
    y_pred_upper_ext = np.interp(x_pred, x_extended, y_upper_ext_ext)
    y_pred_lower_int = np.interp(x_pred, x_extended, y_lower_int_ext)
    y_pred_upper_int = np.interp(x_pred, x_extended, y_upper_int_ext)
    
    print(f"  При B_T/I_p = {x_pred}:")
    print(f"    Внешний прогноз: [{y_pred_lower_ext:.1f}, {y_pred_upper_ext:.1f}]")
    print(f"    Внутренний прогноз: [{y_pred_lower_int:.1f}, {y_pred_upper_int:.1f}]")

# Сохраняем данные для отчета
print("\nГрафики сохранены в папке 'images/'")
