import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull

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
# Используем ±5% как в старой версии, которая работала
delta = 0.05  # 5%

df_reg["R_min"] = df_reg["R_inv"] * (1 - delta)
df_reg["R_max"] = df_reg["R_inv"] * (1 + delta)

# Для графиков создаем также внешние и внутренние оценки
df_reg["R_ext_min"] = df_reg["R_inv"] * 0.9   # ±10%
df_reg["R_ext_max"] = df_reg["R_inv"] * 1.1
df_reg["R_int_min"] = df_reg["R_inv"] * 0.975 # ±2.5%
df_reg["R_int_max"] = df_reg["R_inv"] * 1.025

print("Данные для регрессии:")
print(df_reg.head())
print(f"\nВсего точек: {len(df_reg)}")

# ============================================================
# === ГРАФИК 1: ВНУТРЕННИЕ ИНТЕРВАЛЬНЫЕ ОЦЕНКИ (Рис. 3.4) ===
# ============================================================

plt.figure(figsize=(10, 6))

# Внутренние интервалы
for i, row in df_reg.iterrows():
    plt.plot([row["B_T_div_I_p"], row["B_T_div_I_p"]], 
             [row["R_int_min"], row["R_int_max"]], 
             'r-', alpha=0.5, linewidth=1)

# Точки (центры интервалов)
plt.scatter(df_reg["B_T_div_I_p"], df_reg["R_inv"], 
           color='red', s=20, alpha=0.7, label='Центры интервалов')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Внутренние интервальные оценки инверсий (Рис. 3.4)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# === ГРАФИК 2: ВНЕШНИЕ ИНТЕРВАЛЬНЫЕ ОЦЕНКИ (Рис. 3.5) ===
# ============================================================

plt.figure(figsize=(10, 6))

# Внешние интервалы
for i, row in df_reg.iterrows():
    plt.plot([row["B_T_div_I_p"], row["B_T_div_I_p"]], 
             [row["R_ext_min"], row["R_ext_max"]], 
             'b-', alpha=0.5, linewidth=1)

# Точки (центры интервалов)
plt.scatter(df_reg["B_T_div_I_p"], df_reg["R_inv"], 
           color='blue', s=20, alpha=0.7, label='Центры интервалов')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Внешние интервальные оценки инверсий (Рис. 3.5)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# === ПОСТРОЕНИЕ КОРИДОРА СОВМЕСТНЫХ ЗАВИСИМОСТЕЙ ============
# ============================================================

# Используем те же интервалы, что и в старой работающей версии
x = df_reg["B_T_div_I_p"].values
y_min = df_reg["R_min"].values  # ±5%
y_max = df_reg["R_max"].values  # ±5%

n = len(x)

# ===== Генерация кандидатных прямых (как в старой версии) =====
lines = []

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

print(f"\nСгенерировано кандидатных прямых: {len(lines)}")

# ===== Проверка совместности прямых (как в старой версии) =====
def is_compatible(a, b, x, y_min, y_max):
    """Проверяет, проходит ли прямая через все интервалы"""
    for xi, ymini, ymaxi in zip(x, y_min, y_max):
        y = a * xi + b
        if y < ymini or y > ymaxi:
            return False
    return True

compatible_lines = [
    (a, b) for (a, b) in lines
    if is_compatible(a, b, x, y_min, y_max)
]

print(f"Совместимые прямые: {len(compatible_lines)}")

if len(compatible_lines) == 0:
    print("Предупреждение: нет совместимых прямых. Используем аппроксимацию.")
    # Простая линейная регрессия через центры
    a, b = np.polyfit(x, df_reg["R_inv"].values, 1)
    compatible_lines = [(a, b)]

# Вычисляем границы коридора
x_range = np.linspace(x.min() * 0.9, x.max() * 1.1, 200)
y_lower = np.full_like(x_range, np.inf)
y_upper = np.full_like(x_range, -np.inf)

for a, b in compatible_lines:
    y_vals = a * x_range + b
    y_lower = np.minimum(y_lower, y_vals)
    y_upper = np.maximum(y_upper, y_vals)

# ============================================================
# === ГРАФИК 3: КОРИДОР СОВМЕСТНЫХ ЗАВИСИМОСТЕЙ (Рис. 3.6) ===
# ============================================================

plt.figure(figsize=(12, 8))

# 1. Интервальные данные (как в старой версии)
plt.vlines(x, y_min, y_max, color="black", alpha=0.3, linewidth=1, label="Интервальные данные")

# 2. Коридор совместных зависимостей (заливка)
plt.fill_between(x_range, y_lower, y_upper, 
                 alpha=0.3, color='blue', label='Коридор совместных зависимостей')

# 3. Некоторые допустимые прямые
for a, b in compatible_lines[:10]:  # покажем первые 10
    y_vals = a * x_range + b
    plt.plot(x_range, y_vals, 'b-', alpha=0.2, linewidth=0.5)

# 4. Центры интервалов
plt.scatter(df_reg["B_T_div_I_p"], df_reg["R_inv"], 
           color='black', s=30, alpha=0.7, label='Центры интервалов')

# 5. Выбранная регрессия (центр масс)
a_vals = np.array([a for a, _ in compatible_lines])
b_vals = np.array([b for _, b in compatible_lines])
a_mean = np.mean(a_vals)
b_mean = np.mean(b_vals)

y_mean = a_mean * x_range + b_mean
plt.plot(x_range, y_mean, 'r-', linewidth=2, label='Выбранная регрессия (центр масс)')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Коридор совместных зависимостей (Рис. 3.6)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# === ГРАФИК 4: ПРОГНОЗ ДЛЯ БОЛЬШИХ ЗНАЧЕНИЙ (Рис. 3.7) ===
# ============================================================

plt.figure(figsize=(12, 8))

# Прогноз для большего значения B_T/I_p
x_pred = 0.005  # как в презентации
x_extended = np.linspace(x.min(), x_pred * 1.1, 300)

# Расширяем коридор для прогноза
y_lower_ext = np.full_like(x_extended, np.inf)
y_upper_ext = np.full_like(x_extended, -np.inf)

for a, b in compatible_lines:
    y_vals = a * x_extended + b
    y_lower_ext = np.minimum(y_lower_ext, y_vals)
    y_upper_ext = np.maximum(y_upper_ext, y_vals)

# 1. Коридор совместных зависимостей
plt.fill_between(x_extended, y_lower_ext, y_upper_ext, 
                 alpha=0.3, color='blue', label='Коридор совместных зависимостей')

# 2. Данные
plt.scatter(df_reg["B_T_div_I_p"], df_reg["R_inv"], 
           color='gray', s=20, alpha=0.5, label='Данные')

# 3. Вертикальная линия в точке прогноза
plt.axvline(x=x_pred, color='red', linestyle='--', alpha=0.7, 
            label=f'Прогноз при $B_T/I_p$={x_pred}')

# 4. Интервал прогноза в точке x_pred
y_pred_lower = np.interp(x_pred, x_extended, y_lower_ext)
y_pred_upper = np.interp(x_pred, x_extended, y_upper_ext)

plt.plot([x_pred, x_pred], [y_pred_lower, y_pred_upper], 
         'ro-', linewidth=2, markersize=8, 
         label=f'Прогноз: [{y_pred_lower:.1f}, {y_pred_upper:.1f}]')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Прогноз значений $R_{inv}$ для больших $B_T/I_p$ (Рис. 3.7)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# === ГРАФИК 5: ИНФОРМАЦИОННОЕ МНОЖЕСТВО (Рис. 3.8) ===
# ============================================================

if len(compatible_lines) > 2:
    # Создаем облако точек (a, b)
    a_points = np.array([line[0] for line in compatible_lines])
    b_points = np.array([line[1] for line in compatible_lines])
    
    # Выпуклая оболочка
    points = np.column_stack([a_points, b_points])
    hull = ConvexHull(points)
    
    plt.figure(figsize=(10, 8))
    
    # Точки параметров
    plt.scatter(a_points, b_points, alpha=0.5, s=20, color='blue', label='Допустимые параметры')
    
    # Выпуклая оболочка (информационное множество)
    for simplex in hull.simplices:
        plt.plot(points[simplex, 0], points[simplex, 1], 'r-', alpha=0.7)
    
    # Центр масс
    a_center = np.mean(a_points)
    b_center = np.mean(b_points)
    plt.scatter(a_center, b_center, color='red', s=100, marker='*', 
                label=f'Центр масс: a={a_center:.2f}, b={b_center:.2f}')
    
    plt.xlabel('Наклон (a)')
    plt.ylabel('Свободный член (b)')
    plt.title('Внешнее информационное множество для $R_{inv}$ (Рис. 3.8)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

# ============================================================
# === ГРАФИК 6: СРАВНЕНИЕ ВНУТРЕННИХ И ВНЕШНИХ ОЦЕНОК ===
# ============================================================

plt.figure(figsize=(12, 8))

# Внешние оценки (красные интервалы)
for i, row in df_reg.iterrows():
    plt.plot([row["B_T_div_I_p"], row["B_T_div_I_p"]], 
             [row["R_ext_min"], row["R_ext_max"]], 
             'r-', alpha=0.3, linewidth=1)

# Внутренние оценки (черные интервалы)
for i, row in df_reg.iterrows():
    plt.plot([row["B_T_div_I_p"], row["B_T_div_I_p"]], 
             [row["R_int_min"], row["R_int_max"]], 
             'k-', alpha=0.7, linewidth=2)

# Центры
plt.scatter(df_reg["B_T_div_I_p"], df_reg["R_inv"], 
           color='blue', s=30, alpha=0.7, label='Центры интервалов')

# Регрессия для внешних оценок (через коридор)
if compatible_lines:
    a_ext = np.mean([line[0] for line in compatible_lines])
    b_ext = np.mean([line[1] for line in compatible_lines])
    y_ext = a_ext * x_range + b_ext
    plt.plot(x_range, y_ext, 'r-', linewidth=2, label='Внешняя регрессия')

# Регрессия для внутренних оценок (простая линейная)
x_int = df_reg["B_T_div_I_p"].values
y_int = df_reg["R_inv"].values
a_int, b_int = np.polyfit(x_int, y_int, 1)
y_int_fit = a_int * x_range + b_int
plt.plot(x_range, y_int_fit, 'k-', linewidth=2, label='Внутренняя регрессия')

plt.xlabel(r'$B_T / I_p$')
plt.ylabel(r'$R_{inv}$')
plt.title('Сравнение внутренних и внешних оценок (Рис. 3.7)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

# ============================================================
# === ВЫВОД РЕЗУЛЬТАТОВ ======================================
# ============================================================

print("\n" + "="*60)
print("РЕЗУЛЬТАТЫ:")
print("="*60)

if compatible_lines:
    a_vals = np.array([a for a, _ in compatible_lines])
    b_vals = np.array([b for _, b in compatible_lines])
    
    print(f"Количество совместимых прямых: {len(compatible_lines)}")
    print(f"Диапазон наклона a: [{a_vals.min():.3f}, {a_vals.max():.3f}]")
    print(f"Диапазон свободного члена b: [{b_vals.min():.3f}, {b_vals.max():.3f}]")
    print(f"Выбранная регрессия (центр масс): y = {np.mean(a_vals):.3f} * x + {np.mean(b_vals):.3f}")
    print(f"\nПрогноз при B_T/I_p = {x_pred}:")
    print(f"  Интервал: [{y_pred_lower:.1f}, {y_pred_upper:.1f}]")
    print(f"  Ширина: {y_pred_upper - y_pred_lower:.1f}")
    print(f"  Среднее: {(y_pred_lower + y_pred_upper)/2:.1f}")
else:
    print("Нет совместимых прямых. Использована простая линейная регрессия.")

# ============================================================
# === ДОПОЛНИТЕЛЬНО: Пример из презентации с одним shot ===
# ============================================================

# Для демонстрации возьмем данные для одного shot (как на слайдах)
single_shot_data = """
R_before,R_after,T_before,T_after
0.0,0.0,500,510
0.1,0.1,520,515
0.2,0.2,530,525
0.3,0.3,540,535
0.4,0.4,550,545
0.5,0.5,560,555
0.6,0.6,570,565
0.7,0.7,580,575
0.8,0.8,590,585
0.9,0.9,600,595
1.0,1.0,610,605
"""

# Эта часть кода показывает, как строится интервальное пересечение
# для одного shot (как на слайдах 10-20 презентации)
print("\n" + "="*60)
print("ДЕМОНСТРАЦИЯ ДЛЯ ОДНОГО SHOT (как в презентации):")
print("="*60)
print("(Для полной реализации нужны исходные данные температуры)")
