from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from data_prepare import X_train, y_train, X_test, y_test


def train_evaluate_dt(X_train, y_train, X_test, y_test,
                      max_depth=None, min_samples_split=2, criterion='gini'):
    dt = DecisionTreeClassifier(max_depth=max_depth,
                                min_samples_split=min_samples_split,
                                criterion=criterion,
                                random_state=42)
    dt.fit(X_train, y_train)

    y_pred = dt.predict(X_test)
    y_proba = dt.predict_proba(X_test)[:, 1]

    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_proba)
    }


max_depths = [3, 5, 7]
min_samples_splits = [2, 5, 10]
criterions = ['gini', 'entropy']

best_f1 = 0
best_params = None

for depth in max_depths:
    for split in min_samples_splits:
        for crit in criterions:
            res = train_evaluate_dt(X_train, y_train, X_test, y_test,
                                    max_depth=depth,
                                    min_samples_split=split,
                                    criterion=crit)

            print(f"\nmax_depth={depth}, min_samples_split={split}, criterion={crit}")
            for metric, value in res.items():
                print(f"{metric}: {value:.4f}")

            if res['f1_score'] > best_f1:
                best_f1 = res['f1_score']
                best_params = (depth, split, crit)

print(
    f"\nЛучшие параметры по F1: max_depth={best_params[0]}, min_samples_split={best_params[1]}, criterion={best_params[2]}")

