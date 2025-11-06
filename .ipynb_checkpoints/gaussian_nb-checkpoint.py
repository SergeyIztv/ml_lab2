from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from data_prepare import X_train, y_train, X_test, y_test

# Создаём и обучаем модель
gnb = GaussianNB()
gnb.fit(X_train, y_train)

# Предсказания
y_pred = gnb.predict(X_test)
y_proba = gnb.predict_proba(X_test)[:, 1]  # для ROC-AUC

# Метрики
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_proba)

# Выводим результаты
print("📊 Gaussian Naive Bayes:")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")
print(f"AUC-ROC:   {auc:.4f}")
