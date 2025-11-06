from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pandas as pd
from data_prepare import X_train, y_train, X_test, y_test


def train_evaluate_lda(X_train, y_train, X_test, y_test, solver='svd', shrinkage=None, priors=None):
    if solver == 'svd':
        lda = LinearDiscriminantAnalysis(solver=solver, priors=priors)
    else:
        lda = LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage, priors=priors)

    lda.fit(X_train, y_train)

    y_pred = lda.predict(X_test)
    y_proba = lda.predict_proba(X_test)[:, 1]

    results = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'auc_roc': roc_auc_score(y_test, y_proba)
    }

    return results

solvers = ['svd', 'lsqr', 'eigen']
shrinkages = [None, 0.1, 'auto']
priors_list = [None, [0.5, 0.5], [0.7, 0.3]]

all_results = []

for solver in solvers:
    for shrinkage in shrinkages:
        for priors in priors_list:
            if solver == 'svd' and shrinkage is not None:
                continue  # svd не использует shrinkage
            res = train_evaluate_lda(X_train, y_train, X_test, y_test,
                                     solver=solver, shrinkage=shrinkage, priors=priors)
            res_df = pd.DataFrame([res])

            print(f"solver: {solver}, shrinkage: {shrinkage}, priors: {priors}:")
            for col in ['accuracy', 'precision', 'recall', 'f1_score', 'auc_roc']:
                print(f"{col}: {res_df[col].values[0]:.4f}")
            print()
            res['solver'] = solver
            res['shrinkage'] = shrinkage
            res['priors'] = priors
            all_results.append(res)

results_df = pd.DataFrame(all_results)

best_row = results_df.loc[results_df['f1_score'].idxmax()]
print("Лучшие параметры по F1-score:")
print(f"solver: {best_row['solver']}")
print(f"shrinkage: {best_row['shrinkage']}")
print(f"priors: {best_row['priors']}")
print(f"F1-score: {best_row['f1_score']:.4f}")