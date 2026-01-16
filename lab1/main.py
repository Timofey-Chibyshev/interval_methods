import numpy as np
import struct
import matplotlib.pyplot as plt
from typing import List, Tuple, Callable
from dataclasses import dataclass

@dataclass
class Interval:
    lower: float
    upper: float
    
    def __add__(self, other):
        if isinstance(other, (int, float)):
            return Interval(self.lower + other, self.upper + other)
        return Interval(self.lower + other.lower, self.upper + other.upper)
    
    def __mul__(self, other):
        # Правильное интервальное умножение (учёт всех комбинаций)
        if isinstance(other, (int, float)):
            vals = [self.lower * other, self.upper * other]
            return Interval(min(vals), max(vals))
        # other -- Interval
        a, b = self.lower, self.upper
        c, d = other.lower, other.upper
        products = [a*c, a*d, b*c, b*d]
        return Interval(min(products), max(products))
    
    def __radd__(self, other):
        return self.__add__(other)
    
    def __rmul__(self, other):
        return self.__mul__(other)
    
    def width(self):
        return self.upper - self.lower
    
    def __repr__(self):
        return f"Interval({self.lower:.6g}, {self.upper:.6g})"

class IntervalAnalysis:
    def __init__(self):
        self.X = []
        self.Y = []
        
    def read_thomson_bin(self, path: str) -> np.ndarray:
        """Чтение бинарного файла томсоновского рассеяния"""
        try:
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
        except FileNotFoundError:
            print(f"Файл {path} не найден. Используются синтетические данные.")
            return self.generate_synthetic_data()
    
    def generate_synthetic_data(self) -> np.ndarray:
        """Генерация синтетических данных для тестирования"""
        np.random.seed(42)
        return np.random.normal(0, 0.1, (100, 1024, 8))
    
    def get_avg(self, data):
        """Усреднение данных по кадрам"""
        if len(data) == 0:
            return np.zeros((1024, 8))
        
        avg = np.zeros_like(data[0])
        for i in range(len(data)):
            avg = np.add(avg, data[i])
        return np.divide(avg, len(data))
    
    def scalar_to_interval(self, x: float, rad: float) -> Interval:
        """Преобразование скаляра в интервал"""
        return Interval(x - rad, x + rad)
    
    def scalar_to_interval_vec(self, data: np.ndarray, rad: float) -> List[Interval]:
        """Векторизованное преобразование в интервалы"""
        flattened = data.flatten()
        return [self.scalar_to_interval(x, rad) for x in flattened]
    
    def jaccard_interval(self, x: Interval, y: Interval) -> float:
        a1, b1 = x.lower, x.upper
        a2, b2 = y.lower, y.upper

        numerator = min(b1, b2) - max(a1, a2)
        numerator = max(0.0, numerator)  # важная правка
        denominator = max(b1, b2) - min(a1, a2)

        if denominator <= 0:
            return 0.0
        return numerator / denominator
    
    def jaccard_sets(self, X: List[Interval], Y: List[Interval]) -> np.ndarray:
        """Коэффициент Жаккара для двух множеств интервалов"""
        if len(X) != len(Y):
            min_len = min(len(X), len(Y))
            X = X[:min_len]
            Y = Y[:min_len]
        
        return np.array([self.jaccard_interval(x, y) for x, y in zip(X, Y)])
    
    def coefficient_Jaccard(self, X, Y=None):
        """Если Y is None — J для одного множества интервалов (общий интервал покрытия)"""
        if Y is None:
            if not X:
                return 0.0
            lowers = [x.lower for x in X]
            uppers = [x.upper for x in X]
            numerator = min(uppers) - max(lowers)
            numerator = max(0.0, numerator)
            denominator = max(uppers) - min(lowers)
            return numerator / denominator if denominator > 0 else 0.0
        else:
            # Для двух множеств интервалов: усреднённый pairwise J
            if isinstance(X, Interval) and isinstance(Y, Interval):
                return self.jaccard_interval(X, Y)
            else:
                jaccards = self.jaccard_sets(X, Y)
                return float(np.mean(jaccards)) if len(jaccards) > 0 else 0.0
    
    def golden(self, f, a, b, eps=0.0005):
        """Метод золотого сечения с точностью 0.0005 как в отчете"""
        phi = (3 - np.sqrt(5)) / 2
        x1 = a + phi * (b - a)
        x2 = b - phi * (b - a)
        f1, f2 = f(x1), f(x2)
        
        while abs(b - a) > eps:
            if f1 < f2:
                a, x1, f1 = x1, x2, f2
                x2 = b - phi * (b - a)
                f2 = f(x2)
            else:
                b, x2, f2 = x2, x1, f1
                x1 = a + phi * (b - a)
                f1 = f(x1)
        
        return (a + b) / 2

    def golden_max(self, f: Callable[[float], float], a: float, b: float, eps=5e-4):
        """Горизонт поиска максимума — золотое сечение для максимизации"""
        phi = (np.sqrt(5) - 1) / 2  # ~0.618
        x1 = b - phi * (b - a)
        x2 = a + phi * (b - a)
        f1, f2 = f(x1), f(x2)

        while abs(b - a) > eps:
            if f1 < f2:
                a = x1
                x1 = x2
                f1 = f2
                x2 = a + phi * (b - a)
                f2 = f(x2)
            else:
                b = x2
                x2 = x1
                f2 = f1
                x1 = b - phi * (b - a)
                f1 = f(x1)

        return (a + b) / 2
    
    # Функционалы как в отчете
    def est_a(self, a, X, Y):
        """F1: Ji(X + a, Y) для исходных выборок"""
        X_plus_a = [x + a for x in X]
        result = self.coefficient_Jaccard(X_plus_a, Y)
        return result
    
    def est_t(self, t, X, Y):
        """F1: Ji(X * t, Y) для исходных выборок"""
        X_times_t = [x * t for x in X]
        return self.coefficient_Jaccard(X_times_t, Y)
    
    def interval_mode_fast(self, intervals: List[Interval]) -> Interval:
        """Быстрая интервальная мода — упрощённо возвращаем 'медианный' интервал"""
        if not intervals:
            return Interval(0.0, 0.0)
        centers = [(iv.lower + iv.upper) / 2.0 for iv in intervals]
        idx = int(np.argsort(centers)[len(centers)//2])
        return intervals[idx]

    def est_a_mode(self, a, X, Y):
        """F2: Ji(mode(X + a), mode(Y)) - оптимизированная версия"""
        X_plus_a = [x + a for x in X]
        mode_X = self.interval_mode_fast(X_plus_a)
        mode_Y = self.interval_mode_fast(Y)
        return self.coefficient_Jaccard(mode_X, mode_Y)

    def est_t_mode(self, t, X, Y):
        """F2: Ji(mode(X * t), mode(Y)) - оптимизированная версия"""
        X_times_t = [x * t for x in X]
        mode_X = self.interval_mode_fast(X_times_t)
        mode_Y = self.interval_mode_fast(Y)
        return self.coefficient_Jaccard(mode_X, mode_Y)
    
    def kreinovich_median(self, intervals: List[Interval]) -> Interval:
        """Медиана Крейновича"""
        lowers = [interval.lower for interval in intervals]
        uppers = [interval.upper for interval in intervals]
        
        med_lower = float(np.median(lowers))
        med_upper = float(np.median(uppers))
        
        return Interval(med_lower, med_upper)
    
    def est_a_kre_med(self, a, X, Y):
        """F3: Ji(medK(X + a), medK(Y)) - оптимизированная версия"""
        X_plus_a = [x + a for x in X]
        med_X = self.kreinovich_median(X_plus_a)
        med_Y = self.kreinovich_median(Y)
        return self.coefficient_Jaccard(med_X, med_Y)

    def est_t_kre_med(self, t, X, Y):
        """F3: Ji(medK(X * t), medK(Y)) - оптимизированная версия"""
        X_times_t = [x * t for x in X]
        med_X = self.kreinovich_median(X_times_t)
        med_Y = self.kreinovich_median(Y)
        return self.coefficient_Jaccard(med_X, med_Y)
    
    def prolubnikov_median(self, intervals: List[Interval]) -> Interval:
        """Медиана Пролубникова"""
        centers = [(interval.lower + interval.upper) / 2 for interval in intervals]
        sorted_intervals = [x for _, x in sorted(zip(centers, intervals))]
        
        n = len(sorted_intervals)
        if n % 2 == 0:
            left = sorted_intervals[n // 2 - 1]
            right = sorted_intervals[n // 2]
            return Interval(
                (left.lower + right.lower) / 2,
                (left.upper + right.upper) / 2
            )
        else:
            return sorted_intervals[n // 2]
    
    def est_a_pro_med(self, a, X, Y):
        """F4: Ji(medP(X + a), medP(Y)) - оптимизированная версия"""
        X_plus_a = [x + a for x in X]
        med_X = self.prolubnikov_median(X_plus_a)
        med_Y = self.prolubnikov_median(Y)
        return self.coefficient_Jaccard(med_X, med_Y)

    def est_t_pro_med(self, t, X, Y):
        """F4: Ji(medP(X * t), medP(Y)) - оптимизированная версия"""
        X_times_t = [x * t for x in X]
        med_X = self.prolubnikov_median(X_times_t)
        med_Y = self.prolubnikov_median(Y)
        return self.coefficient_Jaccard(med_X, med_Y)
        
    def run_analysis(self):
        """Оптимизированный основной метод выполнения анализа"""
        print("=== Лабораторная работа №4: Интервальный анализ ===")
        
        # Загрузка данных
        print("\n1. Загрузка данных...")
        x_data = self.read_thomson_bin("-0.205_lvl_side_a_fast_data.bin")
        y_data = self.read_thomson_bin("0.225_lvl_side_a_fast_data.bin")
        
        print("2. Усреднение данных...")
        x_avg = self.get_avg(x_data)
        y_avg = self.get_avg(y_data)
        
        print("3. Создание интервальных выборок...")
        rad = 2 ** (-14)
        
        self.X = self.scalar_to_interval_vec(x_avg, rad)
        self.Y = self.scalar_to_interval_vec(y_avg, rad)
        
        print(f"   Размер выборки X: {len(self.X)}")
        print(f"   Размер выборки Y: {len(self.Y)}")
        
        # ВЫЧИСЛЕНИЕ ГРАНИЦ ПАРАМЕТРОВ
        print("\n4. Определение границ параметров...")
        
        bound_a_l = min([y.lower for y in self.Y]) - max([x.upper for x in self.X])
        bound_a_r = max([y.upper for y in self.Y]) - min([x.lower for x in self.X])
        
        bound_t_l = min([y.lower for y in self.Y]) / max([x.upper for x in self.X])
        bound_t_r = max([y.upper for y in self.Y]) / min([x.lower for x in self.X])
        
        if bound_t_l > 0 and bound_t_r > 0:
            bound_t_l, bound_t_r = -bound_t_r, -bound_t_l
        
        print(f"Диапазон для a: [{bound_a_l:.4f}, {bound_a_r:.4f}]")
        print(f"Диапазон для t: [{bound_t_l:.4f}, {bound_t_r:.4f}]")
        
        # Оптимизация методом золотого сечения
        print("\n5. Оптимизация методом золотого сечения...")
        
        # F1 - исходные выборки
        print("F1 (исходные выборки):")
        a_opt_F1 = self.golden_max(lambda a: self.est_a(a, self.X, self.Y), bound_a_l, bound_a_r)
        t_opt_F1 = self.golden_max(lambda t: self.est_t(t, self.X, self.Y), bound_t_l, bound_t_r)
        val_a_F1 = self.est_a(a_opt_F1, self.X, self.Y)
        val_t_F1 = self.est_t(t_opt_F1, self.X, self.Y)
        
        print(f"a* = {a_opt_F1:.4f} (F={val_a_F1:.4f}), t* = {t_opt_F1:.4f} (F={val_t_F1:.4f})")
        
        # F2 - модальные оценки
        print("\nF2 (модальные оценки):")
        a_opt_F2 = self.golden(lambda a: self.est_a_mode(a, self.X, self.Y), bound_a_l, bound_a_r)
        t_opt_F2 = self.golden(lambda t: self.est_t_mode(t, self.X, self.Y), bound_t_l, bound_t_r)
        val_a_F2 = self.est_a_mode(a_opt_F2, self.X, self.Y)
        val_t_F2 = self.est_t_mode(t_opt_F2, self.X, self.Y)
        
        print(f"a* = {a_opt_F2:.4f} (F={val_a_F2:.4f}), t* = {t_opt_F2:.4f} (F={val_t_F2:.4f})")
        
        # F3 - медиана Крейновича
        print("\nF3 (медиана Крейновича):")
        a_opt_F3 = self.golden(lambda a: self.est_a_kre_med(a, self.X, self.Y), bound_a_l, bound_a_r)
        t_opt_F3 = self.golden(lambda t: self.est_t_kre_med(t, self.X, self.Y), bound_t_l, bound_t_r)
        val_a_F3 = self.est_a_kre_med(a_opt_F3, self.X, self.Y)
        val_t_F3 = self.est_t_kre_med(t_opt_F3, self.X, self.Y)
        
        print(f"a* = {a_opt_F3:.4f} (F={val_a_F3:.4f}), t* = {t_opt_F3:.4f} (F={val_t_F3:.4f})")
        
        # F4 - медиана Пролубникова
        print("\nF4 (медиана Пролубникова):")
        a_opt_F4 = self.golden(lambda a: self.est_a_pro_med(a, self.X, self.Y), bound_a_l, bound_a_r)
        t_opt_F4 = self.golden(lambda t: self.est_t_pro_med(t, self.X, self.Y), bound_t_l, bound_t_r)
        val_a_F4 = self.est_a_pro_med(a_opt_F4, self.X, self.Y)
        val_t_F4 = self.est_t_pro_med(t_opt_F4, self.X, self.Y)
        
        print(f"a* = {a_opt_F4:.4f} (F={val_a_F4:.4f}), t* = {t_opt_F4:.4f} (F={val_t_F4:.4f})")
        
        results = {
            'F1': (a_opt_F1, t_opt_F1, val_a_F1, val_t_F1),
            'F2': (a_opt_F2, t_opt_F2, val_a_F2, val_t_F2),
            'F3': (a_opt_F3, t_opt_F3, val_a_F3, val_t_F3),
            'F4': (a_opt_F4, t_opt_F4, val_a_F4, val_t_F4)
        }
        
        # ВЫВОД РЕЗУЛЬТАТОВ В ТАБЛИЦЕ
        print("\n" + "="*50)
        print("РЕЗУЛЬТАТЫ:")
        print("="*50)
        
        print("\nТаблица 1: Результаты оценки параметров a и t для различных функционалов Ji")
        print("| {:^10} | {:^12} | {:^18} | {:^12} | {:^18} |".format(
            "Метод", "a*", "F(a*)", "t*", "F(t*)"))
        print("|{:^12}|{:^14}|{:^20}|{:^14}|{:^20}|".format("-"*12, "-"*14, "-"*20, "-"*14, "-"*20))
        
        method_order = ['F1', 'F2', 'F3', 'F4']
        method_labels = ['Исходные', 'Модальные', 'Мед.Крейн.', 'Мед.Прол.']
        
        for method, label in zip(method_order, method_labels):
            a_opt, t_opt, F_a, F_t = results[method]
            print("| {:^10} | {:^12.4f} | {:^18.4f} | {:^12.4f} | {:^18.4f} |".format(
                label, a_opt, F_a, t_opt, F_t))
        
        print("+" + "-"*82 + "+")
        
        # Анализ согласованности результатов
        print("\nАнализ согласованности методов:")
        a_values_list = [results[method][0] for method in method_order]
        t_values_list = [results[method][1] for method in method_order]
        
        a_mean = np.mean(a_values_list)
        t_mean = np.mean(t_values_list)
        
        a_std = np.std(a_values_list)
        t_std = np.std(t_values_list)
        
        print(f"Среднее значение a*: {a_mean:.4f} ± {a_std:.4f}")
        print(f"Среднее значение t*: {t_mean:.4f} ± {t_std:.4f}")
        print(f"Относительное стандартное отклонение a*: {a_std/abs(a_mean)*100:.2f}%")
        print(f"Относительное стандартное отклонение t*: {t_std/abs(t_mean)*100:.2f}%")
        
        # ПОСТРОЕНИЕ ГРАФИКОВ
        print("\n6. Построение графиков...")
        
        # Уменьшаем количество точек для ускорения
        a_values = np.linspace(bound_a_l, bound_a_r, 50)
        t_values = np.linspace(bound_t_l, bound_t_r, 50)
        
        # Словари функционалов
        a_funcs = {
            'F1': self.est_a,
            'F2': self.est_a_mode,
            'F3': self.est_a_kre_med,
            'F4': self.est_a_pro_med
        }
        
        t_funcs = {
            'F1': self.est_t,
            'F2': self.est_t_mode,
            'F3': self.est_t_kre_med,
            'F4': self.est_t_pro_med
        }
        
        method_names = {
            'F1': 'Ji(s, X, Y)',
            'F2': 'Ji(s, modeX, modeY)',
            'F3': 'Ji(s, med_KX, med_KY)',
            'F4': 'Ji(s, med_PX, med_PY)'
        }
        
        # Построение отдельных графиков для каждого функционала
        for method in ['F1', 'F2', 'F3', 'F4']:
            self.plot_single_functional(
                method, method_names[method],
                a_funcs[method], t_funcs[method],
                results[method],
                a_values, t_values
            )
        
        # Сравнительные графики
        self.plot_comparison(a_funcs, t_funcs, results, a_values, t_values, method_names)
        
        return results

    def plot_single_functional(self, method_name, display_name, func_a, func_t, result, a_values, t_values):
        """Построение графика для одного функционала"""
        a_opt, t_opt, val_a, val_t = result
        
        # Вычисляем значения функционалов
        print(f"  Вычисление {method_name} для a...")
        Ji_a = [func_a(a, self.X, self.Y) for a in a_values]
        print(f"  Вычисление {method_name} для t...")
        Ji_t = [func_t(t, self.X, self.Y) for t in t_values]
        
        # Создаем фигуру с двумя подграфиками
        plt.figure(figsize=(12, 5))
        
        # График для параметра a
        plt.subplot(1, 2, 1)
        plt.plot(a_values, Ji_a, 'b-', linewidth=2, label=f'F(a)')
        plt.axvline(a_opt, color='r', linestyle='--', label=f'$a^*$ = {a_opt:.4f}')
        plt.scatter(a_opt, val_a, color='red', s=50, zorder=5)
        plt.xlabel('Параметр a')
        plt.ylabel('F(a)')
        plt.title(f'{method_name}: {display_name}\nF(a) максимум: {val_a:.4f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # График для параметра t
        plt.subplot(1, 2, 2)
        plt.plot(t_values, Ji_t, 'g-', linewidth=2, label=f'F(t)')
        plt.axvline(t_opt, color='r', linestyle='--', label=f'$t^*$ = {t_opt:.4f}')
        plt.scatter(t_opt, val_t, color='red', s=50, zorder=5)
        plt.xlabel('Параметр t')
        plt.ylabel('F(t)')
        plt.title(f'{method_name}: {display_name}\nF(t) максимум: {val_t:.4f}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{method_name}.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()

    def plot_comparison(self, a_funcs, t_funcs, results, a_values, t_values, method_names):
        """Оптимизированные сравнительные графики"""
        colors = ['blue', 'green', 'red', 'purple']
        
        # Сравнение для параметра a
        print("  Построение сравнительного графика для a...")
        plt.figure(figsize=(12, 8))
        
        all_Ji_a = {}
        for method in ['F1', 'F2', 'F3', 'F4']:
            print(f"    Вычисление {method} для a...")
            Ji_a = [a_funcs[method](a, self.X, self.Y) for a in a_values]
            all_Ji_a[method] = Ji_a
        
        for idx, method in enumerate(['F1', 'F2', 'F3', 'F4']):
            Ji_a = all_Ji_a[method]
            a_opt, _, val_a, _ = results[method]
            
            plt.plot(a_values, Ji_a, color=colors[idx], linewidth=2, 
                    label=f'{method}: {method_names[method]}\n$a^*$={a_opt:.4f}, F={val_a:.4f}')
            plt.axvline(a_opt, color=colors[idx], linestyle='--', alpha=0.7)
        
        plt.xlabel('Параметр a')
        plt.ylabel('F(a)')
        plt.title('Сравнение всех методов оценки параметра a')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('comparison_a.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()
        
        # Сравнение для параметра t
        print("  Построение сравнительного графика для t...")
        plt.figure(figsize=(12, 8))
        
        all_Ji_t = {}
        for method in ['F1', 'F2', 'F3', 'F4']:
            print(f"    Вычисление {method} для t...")
            Ji_t = [t_funcs[method](t, self.X, self.Y) for t in t_values]
            all_Ji_t[method] = Ji_t
        
        for idx, method in enumerate(['F1', 'F2', 'F3', 'F4']):
            Ji_t = all_Ji_t[method]
            _, t_opt, _, val_t = results[method]
            
            plt.plot(t_values, Ji_t, color=colors[idx], linewidth=2, 
                    label=f'{method}: {method_names[method]}\n$t^*$={t_opt:.4f}, F={val_t:.4f}')
            plt.axvline(t_opt, color=colors[idx], linestyle='--', alpha=0.7)
        
        plt.xlabel('Параметр t')
        plt.ylabel('F(t)')
        plt.title('Сравнение всех методов оценки параметра t')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('comparison_t.png', dpi=300, bbox_inches='tight')
        plt.show()
        plt.close()

# Запуск анализа
if __name__ == "__main__":
    analyzer = IntervalAnalysis()
    results = analyzer.run_analysis()