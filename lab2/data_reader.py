import pandas as pd

# Пути к файлам
path_normalised = "normalised_export.csv"
path_inversion = "inversion_radius.csv"

# Чтение данных
df_normalised = pd.read_csv(
    path_normalised,
    sep=",",
    encoding="cp1251"
)

df_inversion = pd.read_csv(
    path_inversion,
    sep=",",
    encoding="cp1251"
)

# ===== normalised_export.csv =====
print("=== normalised_export.csv ===")
print("Shape:", df_normalised.shape)
print("Columns:", df_normalised.columns.tolist())
print(df_normalised.head(), "\n")

# ===== inversion_radius.csv =====
print("=== inversion_radius.csv ===")
print("Shape:", df_inversion.shape)
print("Columns:", df_inversion.columns.tolist())
print(df_inversion.head())
