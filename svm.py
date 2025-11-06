from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from data_prepare import X_train, y_train, X_test, y_test


def train_evaluate_svm(X_train, y_train, X_test, y_test,
                        kernel='rbf', C=1.0, gamma='scale', degree=3):
    model = SVC(kernel=kernel, C=C, gamma=gamma, degree=degree,
                probability=True, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "auc_roc": roc_auc_score(y_test, y_proba)
    }
    return metrics


kernels = ['linear', 'rbf']
C_values = [0.1, 1.0, 10.0]
gammas = ['scale', 'auto']

for kernel in kernels:
    for C in C_values:
        for gamma in gammas:
            res = train_evaluate_svm(X_train, y_train, X_test, y_test,
                                     kernel=kernel, C=C, gamma=gamma)
            print(f"\nkernel: {kernel}, C: {C}, gamma: {gamma}")
            print(f"accuracy:  {res['accuracy']:.4f}")
            print(f"precision: {res['precision']:.4f}")
            print(f"recall:    {res['recall']:.4f}")
            print(f"f1_score:  {res['f1_score']:.4f}")
            print(f"auc_roc:   {res['auc_roc']:.4f}")
