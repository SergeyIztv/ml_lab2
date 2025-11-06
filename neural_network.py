import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import datetime
from tensorflow.keras.callbacks import TensorBoard
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential

from data_prepare import X_train, y_train, X_test, y_test
import os

def train_evaluate_nn(X_train, y_train, X_test, y_test,
                      hidden_layers=[32, 16],
                      dropout_rate=0.2,
                      optimizer='adam',
                      epochs=50,
                      batch_size=32,
                      verbose=0,
                      use_tensorboard=True):
    if hasattr(y_train, "to_numpy"):
        y_train = y_train.to_numpy()
    if hasattr(y_test, "to_numpy"):
        y_test = y_test.to_numpy()

    model = Sequential()
    model.add(Dense(hidden_layers[0], input_shape=(X_train.shape[1],), activation='relu'))
    model.add(Dropout(dropout_rate))
    for units in hidden_layers[1:]:
        model.add(Dense(units, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer=optimizer, loss='binary_crossentropy', metrics=['accuracy'])

    callbacks = []
    if use_tensorboard:
        log_dir = os.path.join("logs/fit", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
        tensorboard_callback = TensorBoard(log_dir=log_dir, histogram_freq=1)
        callbacks.append(tensorboard_callback)

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=verbose
    )

    y_proba = model.predict(X_test).flatten()
    y_pred = (y_proba >= 0.5).astype(int)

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

hidden_layers_options = [[32,16], [64,32], [32,16,8]]
dropout_options = [0.2, 0.3]
optimizers = ['adam', 'rmsprop']

best_f1 = 0
best_params = None

for hl in hidden_layers_options:
    for dr in dropout_options:
        for opt in optimizers:
            print(f"\nhidden_layers={hl}, dropout={dr}, optimizer={opt}")
            res = train_evaluate_nn(
                X_train, y_train, X_test, y_test,
                hidden_layers=hl,
                dropout_rate=dr,
                optimizer=opt,
                epochs=50,
                batch_size=32,
                verbose=0
            )
            if res['f1_score'] > best_f1:
                best_f1 = res['f1_score']
                best_params = (hl, dr, opt)

print(f"\nЛучшие параметры по F1: hidden_layers={best_params[0]}, dropout={best_params[1]}, optimizer={best_params[2]}")
print(f"F1-score: {best_f1:.4f}")