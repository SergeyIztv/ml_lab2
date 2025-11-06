from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from data_prepare import X_train, y_train, X_test, y_test


def train_evaluate_gnb(X_train, y_train, X_test, y_test, var_smoothing=1e-9):
    gnb = GaussianNB(var_smoothing=var_smoothing)
    gnb.fit(X_train, y_train)

    y_pred = gnb.predict(X_test)
    y_proba = gnb.predict_proba(X_test)[:, 1]  # для ROC-AUC

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_proba)
    }

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    return metrics


var_smoothing_options = [1e-9, 1e-8, 1e-7, 1e-6]

best_f1 = 0
best_vs = None

for vs in var_smoothing_options:
    print(f"\nvar_smoothing={vs}")
    res = train_evaluate_gnb(X_train, y_train, X_test, y_test, var_smoothing=vs)

    if res['f1_score'] > best_f1:
        best_f1 = res['f1_score']
        best_vs = vs

print(f"\nЛучший var_smoothing={best_vs}, F1-score={best_f1:.4f}")
