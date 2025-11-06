from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from data_prepare import X_train, y_train, X_test, y_test


def train_evaluate_knn(X_train, y_train, X_test, y_test, k=5, weights='uniform', p=2):
    """Обучает kNN с заданными параметрами и возвращает метрики"""
    model = KNeighborsClassifier(n_neighbors=k, weights=weights, p=p)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_proba)
    }


k_values = [3, 5, 7, 9]
weights_options = ['uniform', 'distance']
p_values = [1, 2]  # 1 — манхэттен, 2 — евклид

best_f1 = 0
best_params = None
results = []

for k in k_values:
    for w in weights_options:
        for p in p_values:
            res = train_evaluate_knn(X_train, y_train, X_test, y_test, k=k, weights=w, p=p)
            results.append((k, w, p, res))

            print(f"\nk={k}, weights={w}, p={p}")
            for metric, value in res.items():
                print(f"{metric}: {value:.4f}")

            if res['f1_score'] > best_f1:
                best_f1 = res['f1_score']
                best_params = (k, w, p)

print(f"\nЛучшие параметры по F1: k={best_params[0]}, weights={best_params[1]}, p={best_params[2]}")
print(f"F1-score: {best_f1:.4f}")
