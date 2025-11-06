from empulse.datasets import load_give_me_some_credit
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

dataset = load_give_me_some_credit()
X_data = dataset.data
y_data = dataset.target

X_df = pd.DataFrame(X_data, columns=dataset.feature_names)
y_s = pd.Series(y_data, name='target')

df = pd.concat([X_df, y_s], axis=1)
class_0 = df[df['target'] == 0].sample(n=5000, random_state=42)
class_1 = df[df['target'] == 1].sample(n=5000, random_state=42)
df = pd.concat([class_0, class_1]).reset_index(drop=True)

print("Количество пропусков в данных:")
print(df.isnull().sum())

df = df.fillna(df.mean(numeric_only=True))

X = df.drop('target', axis=1)
y = df['target']

print("\nМинимумы и максимумы по признакам (до масштабирования):")
print(X.describe().loc[['min', 'max']])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print("\nРаспределение классов:")
print(df['target'].value_counts())
print(f"\nОбучающая выборка: {X_train.shape}, Тестовая выборка: {X_test.shape}")

print("\n🔹 Примеры класса 0 (не-должники):")
print(df[df['target'] == 0].head())

print("\n🔸 Примеры класса 1 (должники):")
print(df[df['target'] == 1].head())
