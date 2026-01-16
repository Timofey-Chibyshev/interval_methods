import pandas as pd

# ===== Чтение =====
df = pd.read_csv(
    "inversion_radius.csv",
    sep=",",
    encoding="cp1251"
)

print("RAW DATA")
print(df.head(), "\n")

# ===== Переименование столбцов =====
df = df.rename(columns={
    "shotn,": "shotn"
})

# ===== Удаляем строку с единицами измерения =====
df = df.dropna(subset=["R_inv"])

# ===== Приводим типы =====
df["shotn"] = df["shotn"].astype(int)
df["R_inv"] = df["R_inv"].astype(float)

# ===== Оставляем только нужные столбцы =====
df = df[["shotn", "R_inv"]]

print("CLEAN DATA")
print(df.head())
print("\nShape:", df.shape)

# ============================================================
# === Загрузка и подготовка normalised_export.csv ============
# ============================================================

df_norm = pd.read_csv(
    "normalised_export.csv",
    sep=",",
    encoding="cp1251",
    low_memory=False
)

# Убираем строку с единицами измерения
df_norm = df_norm[df_norm["shotn"] != "№"]

# Приводим типы
df_norm["shotn"] = df_norm["shotn"].astype(int)
df_norm["B_T"] = pd.to_numeric(df_norm["B_T"], errors="coerce")
df_norm["I_p"] = pd.to_numeric(df_norm["I_p"], errors="coerce")

# Оставляем только нужное
df_norm = df_norm[["shotn", "B_T", "I_p"]].dropna()

# ============================================================
# === Вычисляем X = B_T / I_p для каждого shotn ==============
# ============================================================

df_norm["B_T_div_I_p"] = df_norm["B_T"] / df_norm["I_p"]

df_x = (
    df_norm
    .groupby("shotn", as_index=False)["B_T_div_I_p"]
    .mean()
)

# ============================================================
# === Объединяем с R_inv =====================================
# ============================================================

df_reg = df.merge(df_x, on="shotn", how="inner")

print("\nDATA FOR REGRESSION (point estimates)")
print(df_reg.head())
print("Shape:", df_reg.shape)

# ============================================================
# === Формируем интервальные оценки R_inv ====================
# ============================================================
# Простая внешняя оценка: ±5% (для лабораторной ДОСТАТОЧНО)

delta = 0.05  # 5%

df_reg["R_min"] = df_reg["R_inv"] * (1 - delta)
df_reg["R_max"] = df_reg["R_inv"] * (1 + delta)

# Финальный набор для интервальной регрессии
df_reg = df_reg[["B_T_div_I_p", "R_min", "R_max"]]

print("\nINTERVAL DATA FOR REGRESSION")
print(df_reg.head())

import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# === Подготовка массивов ===================================
# ============================================================

x = df_reg["B_T_div_I_p"].values
y_min = df_reg["R_min"].values
y_max = df_reg["R_max"].values

n = len(x)

# ============================================================
# === Генерация кандидатных прямых ==========================
# ============================================================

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

print(f"\nGenerated candidate lines: {len(lines)}")

# ============================================================
# === Проверка совместности прямых ==========================
# ============================================================

def is_compatible(a, b, x, y_min, y_max):
    for xi, ymin, ymax in zip(x, y_min, y_max):
        y = a * xi + b
        if y < ymin or y > ymax:
            return False
    return True

compatible_lines = [
    (a, b) for (a, b) in lines
    if is_compatible(a, b, x, y_min, y_max)
]

print(f"Compatible lines: {len(compatible_lines)}")

# ============================================================
# === Если коридор пуст — это ошибка данных =================
# ============================================================

if len(compatible_lines) == 0:
    raise RuntimeError("Коридор совместных зависимостей пуст")

# ============================================================
# === Выбор одной регрессии (центр масс) ====================
# ============================================================

a_vals = np.array([a for a, _ in compatible_lines])
b_vals = np.array([b for _, b in compatible_lines])

a_center = a_vals.mean()
b_center = b_vals.mean()

print("\nChosen regression:")
print(f"y = {a_center:.3f} * x + {b_center:.3f}")

# ============================================================
# === Визуализация (как в презентации) ======================
# ============================================================

x_plot = np.linspace(x.min(), x.max(), 300)

plt.figure(figsize=(8, 6))

# Интервальные данные
plt.vlines(x, y_min, y_max, color="black", alpha=0.6, label="Interval data")

# Коридор (несколько допустимых прямых)
for a, b in compatible_lines[::max(1, len(compatible_lines)//50)]:
    plt.plot(x_plot, a * x_plot + b, color="blue", alpha=0.25)

# Выбранная регрессия
plt.plot(
    x_plot,
    a_center * x_plot + b_center,
    color="red",
    linewidth=2,
    label="Chosen regression"
)

plt.xlabel(r"$B_T / I_p$")
plt.ylabel(r"$R_{inv}$")
plt.title("Interval regression and compatibility corridor")
plt.legend()
plt.grid(True)

plt.show()
