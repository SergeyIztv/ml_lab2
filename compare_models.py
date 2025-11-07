import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, auc
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from data_prepare import X_train, y_train, X_test, y_test


# --- Универсальная функция оценки модели ---
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "auc_roc": roc_auc_score(y_test, y_proba),
    }


# --- Визуализация всех ROC-кривых ---
def visualize_all_roc(trained_models, X_test, y_test):
    plt.figure(figsize=(8, 6))

    for model_name, model in trained_models.items():
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{model_name} (AUC = {roc_auc:.3f})')

    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    plt.title('ROC-кривые для всех моделей')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.legend(loc='lower right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# --- Визуализация гистограмм метрик для каждой модели ---
def visualize_metrics(results_df):
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    colors = ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3']

    for _, row in results_df.iterrows():
        model_name = row['model']
        values = [row[m] for m in metrics]

        plt.figure(figsize=(6, 4))
        plt.bar(metrics, values, color=colors)
        plt.ylim(0, 1)
        for i, v in enumerate(values):
            plt.text(i, v + 0.02, f'{v:.3f}', ha='center', fontweight='bold')
        plt.title(f'{model_name} — Метрики')
        plt.tight_layout()
        plt.show()


# --- Финальная функция сравнения ---
def compare_models(X_train, y_train, X_test, y_test):
    trained_models = {}
    results = []

    # GaussianNB
    gnb = GaussianNB(var_smoothing=1e-8)
    gnb.fit(X_train, y_train)
    res = evaluate_model(gnb, X_test, y_test)
    res['model'] = 'GaussianNB'
    results.append(res)
    trained_models['GaussianNB'] = gnb

    # Decision Tree
    dt = DecisionTreeClassifier(max_depth=5, min_samples_split=5, criterion='entropy', random_state=42)
    dt.fit(X_train, y_train)
    res = evaluate_model(dt, X_test, y_test)
    res['model'] = 'Decision Tree'
    results.append(res)
    trained_models['Decision Tree'] = dt

    # LDA
    lda = LinearDiscriminantAnalysis(solver='lsqr', shrinkage=0.1)
    lda.fit(X_train, y_train)
    res = evaluate_model(lda, X_test, y_test)
    res['model'] = 'LDA'
    results.append(res)
    trained_models['LDA'] = lda

    # SVM
    svm = SVC(kernel='rbf', C=10.0, gamma='scale', probability=True, random_state=42)
    svm.fit(X_train, y_train)
    res = evaluate_model(svm, X_test, y_test)
    res['model'] = 'SVM'
    results.append(res)
    trained_models['SVM'] = svm

    # KNN
    knn = KNeighborsClassifier(n_neighbors=7, weights='distance', p=2)
    knn.fit(X_train, y_train)
    res = evaluate_model(knn, X_test, y_test)
    res['model'] = 'KNN'
    results.append(res)
    trained_models['KNN'] = knn

    # --- Сводная таблица ---
    df = pd.DataFrame(results)
    df_sorted = df.sort_values(by="f1_score", ascending=False)
    print("\nСравнение моделей:")
    print(df_sorted.round(4))

    # --- Визуализация ---
    visualize_all_roc(trained_models, X_test, y_test)
    visualize_metrics(df_sorted)


# --- Запуск ---
compare_models(X_train, y_train, X_test, y_test)
