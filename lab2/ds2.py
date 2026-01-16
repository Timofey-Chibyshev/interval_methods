import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

# ===== ЧТЕНИЕ И ПОДГОТОВКА ДАННЫХ =====
# Чтение основных данных
df = pd.read_csv("inversion_radius.csv", sep=",", encoding="cp1251")
df = df.rename(columns={"shotn,": "shotn"})
df = df.dropna(subset=["R_inv"])
df["shotn"] = df["shotn"].astype(int)

# Чтение нормализованных данных
df_norm = pd.read_csv("normalised_export.csv", sep=",", encoding="cp1251", low_memory=False)
df_norm = df_norm[df_norm["shotn"] != "№"]

# Преобразование типов
df_norm["shotn"] = pd.to_numeric(df_norm["shotn"], errors="coerce")
df_norm["time"] = pd.to_numeric(df_norm["time"], errors="coerce")
df_norm["R"] = pd.to_numeric(df_norm["R"], errors="coerce")
df_norm["<Te>"] = pd.to_numeric(df_norm["<Te>"], errors="coerce")
df_norm["T_e/<Te>"] = pd.to_numeric(df_norm["T_e/<Te>"], errors="coerce")

# Вычисление фактической температуры T_e = (T_e/<Te>) * <Te>
df_norm["T_e"] = df_norm["T_e/<Te>"] * df_norm["<Te>"]

# ===== ВЫБОР КОНКРЕТНОГО ВЫСТРЕЛА =====
# Используем shot 43043 как в презентации (слайд 13)
# Если его нет, берем первый доступный
target_shot = 43043
if target_shot not in df_norm["shotn"].values:
    target_shot = df_norm["shotn"].iloc[0]
    print(f"Выстрел 43043 не найден, используем {target_shot}")

# Находим времена до и после пилообразного колебания
shot_info = df[df["shotn"] == target_shot]
if not shot_info.empty:
    time_before = shot_info["ts_time 1"].iloc[0]
    time_after = shot_info["ts_time 2"].iloc[0]
    print(f"Выстрел {target_shot}: время до = {time_before}, время после = {time_after}")
else:
    # Если нет в inversion_radius.csv, берем ближайшие времена из нормализованных данных
    times = sorted(df_norm[df_norm["shotn"] == target_shot]["time"].unique())
    time_before = times[len(times)//3]  # примерно 1/3
    time_after = times[2*len(times)//3]  # примерно 2/3
    print(f"Выстрел {target_shot}: выбраны времена {time_before} и {time_after}")

# ===== ПОЛУЧЕНИЕ ДАННЫХ ДЛЯ ГРАФИКА ТЕМПЕРАТУРЫ =====
# Данные до пилообразного колебания
data_before = df_norm[
    (df_norm["shotn"] == target_shot) & 
    (abs(df_norm["time"] - time_before) < 0.1)  # небольшой допуск по времени
].copy()

# Данные после пилообразного колебания
data_after = df_norm[
    (df_norm["shotn"] == target_shot) & 
    (abs(df_norm["time"] - time_after) < 0.1)
].copy()

# Если данных недостаточно, берем ближайшие по времени
if len(data_before) < 3:
    times = sorted(df_norm[df_norm["shotn"] == target_shot]["time"].unique())
    nearest_time = min(times, key=lambda x: abs(x - time_before))
    data_before = df_norm[
        (df_norm["shotn"] == target_shot) & 
        (df_norm["time"] == nearest_time)
    ].copy()

if len(data_after) < 3:
    times = sorted(df_norm[df_norm["shotn"] == target_shot]["time"].unique())
    nearest_time = min(times, key=lambda x: abs(x - time_after))
    data_after = df_norm[
        (df_norm["shotn"] == target_shot) & 
        (df_norm["time"] == nearest_time)
    ].copy()

# Сортировка по радиусу
data_before = data_before.sort_values("R")
data_after = data_after.sort_values("R")

print(f"\nДанные до пилообразного колебания: {len(data_before)} точек")
print(f"Данные после пилообразного колебания: {len(data_after)} точек")

# ===== СОЗДАНИЕ ИНТЕРВАЛЬНЫХ ОЦЕНОК =====
# Предполагаем погрешность 5% как в работе
error_percent = 0.05

# Создаем интервальные оценки
data_before["T_e_min"] = data_before["T_e"] * (1 - error_percent)
data_before["T_e_max"] = data_before["T_e"] * (1 + error_percent)
data_after["T_e_min"] = data_after["T_e"] * (1 - error_percent)
data_after["T_e_max"] = data_after["T_e"] * (1 + error_percent)

# ===== ГРАФИК 1: ТЕМПЕРАТУРА ЭЛЕКТРОНОВ ОТ РАДИУСА С КОРИДОРАМИ =====
plt.figure(figsize=(12, 8))

# Интервалы до пилообразного колебания (зеленый)
plt.fill_between(data_before["R"], data_before["T_e_min"], data_before["T_e_max"],
                 alpha=0.3, color='#2ecc71', label='До пилообразного колебания (интервал)')
plt.plot(data_before["R"], data_before["T_e"], 'g^-', linewidth=1.5, markersize=5,
         label=f'До (t={time_before:.1f} мс)')

# Интервалы после пилообразного колебания (синий)
plt.fill_between(data_after["R"], data_after["T_e_min"], data_after["T_e_max"],
                 alpha=0.3, color='#3498db', label='После пилообразного колебания (интервал)')
plt.plot(data_after["R"], data_after["T_e"], 'bs--', linewidth=1.5, markersize=5,
         label=f'После (t={time_after:.1f} мс)')

plt.title(f'Профиль температуры электронов до и после пилообразного колебания\nВыстрел {target_shot}')
plt.xlabel('Радиус R (см)')
plt.ylabel('Температура T_e (эВ)')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig('images/fig_temperature_profiles.png', dpi=300)
plt.show()

# ===== ВЫЧИСЛЕНИЕ ИНДЕКСА ЖАККАРА =====
# Для вычисления индекса Жаккара нам нужно интерполировать данные на общую сетку
common_R = np.linspace(
    max(data_before["R"].min(), data_after["R"].min()),
    min(data_before["R"].max(), data_after["R"].max()),
    200
)

# Интерполяция нижних и верхних границ
interp_before_min = interp1d(data_before["R"], data_before["T_e_min"], 
                            bounds_error=False, fill_value="extrapolate")
interp_before_max = interp1d(data_before["R"], data_before["T_e_max"],
                            bounds_error=False, fill_value="extrapolate")
interp_after_min = interp1d(data_after["R"], data_after["T_e_min"],
                           bounds_error=False, fill_value="extrapolate")
interp_after_max = interp1d(data_after["R"], data_after["T_e_max"],
                           bounds_error=False, fill_value="extrapolate")

# Вычисляем на общей сетке
T_before_min_interp = interp_before_min(common_R)
T_before_max_interp = interp_before_max(common_R)
T_after_min_interp = interp_after_min(common_R)
T_after_max_interp = interp_after_max(common_R)

# Функция для вычисления индекса Жаккара для двух интервалов
def jaccard_index(a_min, a_max, b_min, b_max):
    """Вычисляет индекс Жаккара для двух интервалов [a_min, a_max] и [b_min, b_max]"""
    # Пересечение
    intersection_min = max(a_min, b_min)
    intersection_max = min(a_max, b_max)
    
    # Объединение
    union_min = min(a_min, b_min)
    union_max = max(a_max, b_max)
    
    # Если нет пересечения
    if intersection_min > intersection_max:
        return 0.0
    
    # Длины
    intersection_len = intersection_max - intersection_min
    union_len = union_max - union_min
    
    if union_len == 0:
        return 1.0  # Оба интервала - точки и совпадают
    
    return intersection_len / union_len

# Вычисляем индекс Жаккара для каждой точки сетки
jaccard_values = []
for i in range(len(common_R)):
    ji = jaccard_index(
        T_before_min_interp[i], T_before_max_interp[i],
        T_after_min_interp[i], T_after_max_interp[i]
    )
    jaccard_values.append(ji)

jaccard_values = np.array(jaccard_values)

# ===== ГРАФИК 2: ИНДЕКС ЖАККАРА ДЛЯ ПЕРЕСЕКАЮЩИХСЯ КОРИДОРОВ =====
plt.figure(figsize=(12, 8))

# График индекса Жаккара
plt.plot(common_R, jaccard_values, color='#3498db', linewidth=2, label='Индекс Жаккара J(r)')

# Горизонтальные линии для пороговых значений
plt.axhline(y=0.5, color='black', linestyle='-', linewidth=1.5, alpha=0.7, 
            label='Порог J=0.5 (внутренняя оценка)')
plt.axhline(y=0, color='red', linestyle='--', linewidth=1.5, alpha=0.7,
            label='Порог J=0 (внешняя оценка)')

# Заливка области с высоким индексом Жаккара
high_ji_mask = jaccard_values >= 0.5
if np.any(high_ji_mask):
    plt.fill_between(common_R, 0, jaccard_values, where=high_ji_mask,
                     alpha=0.3, color='green', label='Область с J ≥ 0.5')

# Находим радиус инверсии (точка максимального индекса Жаккара)
max_ji_idx = np.argmax(jaccard_values)
R_inv = common_R[max_ji_idx]
max_ji = jaccard_values[max_ji_idx]

# Отмечаем радиус инверсии на графике
plt.scatter([R_inv], [max_ji], color='red', s=100, zorder=5,
            label=f'R_inv = {R_inv:.1f} см (J={max_ji:.3f})')
plt.axvline(x=R_inv, color='red', linestyle=':', linewidth=1.5, alpha=0.5)

plt.title(f'Индекс Жаккара для пересечения температурных профилей\nВыстрел {target_shot}')
plt.xlabel('Радиус R (см)')
plt.ylabel('Индекс Жаккара J(r)')
plt.ylim(-0.05, 1.1)
plt.grid(True, alpha=0.3)
plt.legend(loc='upper right')
plt.tight_layout()
plt.savefig('images/fig_jaccard_index.png', dpi=300)
plt.show()

# ===== ГРАФИК 3: КОМБИНИРОВАННЫЙ ГРАФИК =====
# Температура и индекс Жаккара на одном графике (две оси Y)
fig, ax1 = plt.subplots(figsize=(14, 8))

# Левая ось Y: температура
color1 = '#2ecc71'
ax1.set_xlabel('Радиус R (см)')
ax1.set_ylabel('Температура T_e (эВ)', color=color1)
ax1.tick_params(axis='y', labelcolor=color1)

# Температурные профили
ax1.fill_between(data_before["R"], data_before["T_e_min"], data_before["T_e_max"],
                 alpha=0.2, color='green')
ax1.plot(data_before["R"], data_before["T_e"], 'g-', linewidth=2, label='До пилообразного колебания')

ax1.fill_between(data_after["R"], data_after["T_e_min"], data_after["T_e_max"],
                 alpha=0.2, color='blue')
ax1.plot(data_after["R"], data_after["T_e"], 'b-', linewidth=2, label='После пилообразного колебания')

# Правая ось Y: индекс Жаккара
ax2 = ax1.twinx()
color2 = '#e74c3c'
ax2.set_ylabel('Индекс Жаккара J(r)', color=color2)
ax2.tick_params(axis='y', labelcolor=color2)

# Индекс Жаккара
ax2.plot(common_R, jaccard_values, color=color2, linewidth=2, label='Индекс Жаккара')
ax2.fill_between(common_R, 0, jaccard_values, where=(jaccard_values >= 0.5),
                 alpha=0.2, color='red')
ax2.axhline(y=0.5, color='black', linestyle='--', linewidth=1, alpha=0.7)

# Вертикальная линия для радиуса инверсии
ax2.axvline(x=R_inv, color='red', linestyle=':', linewidth=1.5, alpha=0.5)

plt.title(f'Профиль температуры и индекс Жаккара\nВыстрел {target_shot}')
fig.tight_layout()
plt.savefig('images/fig_combined.png', dpi=300)
plt.show()

# ===== ВЫВОД РЕЗУЛЬТАТОВ =====
print("\n" + "="*60)
print("РЕЗУЛЬТАТЫ АНАЛИЗА ПРОФИЛЯ ТЕМПЕРАТУРЫ:")
print("="*60)
print(f"Выстрел: {target_shot}")
print(f"Время до пилообразного колебания: {time_before:.1f} мс")
print(f"Время после пилообразного колебания: {time_after:.1f} мс")
print(f"Количество точек (до/после): {len(data_before)} / {len(data_after)}")
print(f"Диапазон радиусов (до): [{data_before['R'].min():.1f}, {data_before['R'].max():.1f}] см")
print(f"Диапазон радиусов (после): [{data_after['R'].min():.1f}, {data_after['R'].max():.1f}] см")
print(f"Максимальная температура (до): {data_before['T_e'].max():.1f} эВ")
print(f"Максимальная температура (после): {data_after['T_e'].max():.1f} эВ")
print(f"\nРАДИУС ИНВЕРСИИ (по индексу Жаккара):")
print(f"  R_inv = {R_inv:.1f} см")
print(f"  Максимальный индекс Жаккара: {max_ji:.3f}")
print(f"  Область с J ≥ 0.5: R ∈ [{common_R[jaccard_values >= 0.5].min():.1f}, "
      f"{common_R[jaccard_values >= 0.5].max():.1f}] см")

# ===== ДОПОЛНИТЕЛЬНО: СОХРАНЕНИЕ ДАННЫХ ДЛЯ ОТЧЕТА =====
# Сохраняем данные для возможного использования в отчете
combined_data = pd.DataFrame({
    'R': common_R,
    'Jaccard': jaccard_values,
    'T_before_min': interp_before_min(common_R),
    'T_before_max': interp_before_max(common_R),
    'T_before_avg': (interp_before_min(common_R) + interp_before_max(common_R)) / 2,
    'T_after_min': interp_after_min(common_R),
    'T_after_max': interp_after_max(common_R),
    'T_after_avg': (interp_after_min(common_R) + interp_after_max(common_R)) / 2
})
combined_data.to_csv('images/temperature_jaccard_data.csv', index=False)

print("\nДанные сохранены в 'images/temperature_jaccard_data.csv'")
print("Графики сохранены в папке 'images/':")
print("  1. fig_temperature_profiles.png - профили температуры с коридорами")
print("  2. fig_jaccard_index.png - индекс Жаккара")
print("  3. fig_combined.png - комбинированный график")
