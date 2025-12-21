import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models, callbacks

# ============================================================
# 1. CẤU HÌNH CHUNG
# ============================================================

DATA_DIR = "."
TRAIN_FILE = "landmarks_train.csv"
VAL_FILE   = "landmarks_val.csv"
TEST_FILE  = "landmarks_test.csv"

MODEL_PATH = "vsl_landmarks_model.h5"
BEST_MODEL_PATH = "best_vsl_landmarks_model.h5"
SCALER_PATH = "scaler.pkl"
LABEL_ENCODER_PATH = "label_encoder.pkl"

EPOCHS = 50
BATCH_SIZE = 32
INPUT_DIM = 63  

# ============================================================
# 2. KIỂM TRA GPU
# ============================================================

def setup_gpu():
    print("=" * 60)
    print("KIỂM TRA GPU")
    print("=" * 60)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"Sử dụng GPU: {gpus[0].name}")
    else:
        print("Không tìm thấy GPU, training trên CPU")

    print(f"TensorFlow version: {tf.__version__}")
    print("=" * 60 + "\n")

# ============================================================
# 3. LOAD & TIỀN XỬ LÝ DỮ LIỆU
# ============================================================

def load_data():
    train = pd.read_csv(TRAIN_FILE)
    val   = pd.read_csv(VAL_FILE)
    test  = pd.read_csv(TEST_FILE)

    X_train, y_train = train.drop("label", axis=1).values, train["label"]
    X_val,   y_val   = val.drop("label", axis=1).values,   val["label"]
    X_test,  y_test  = test.drop("label", axis=1).values,  test["label"]

    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_data(X_train, X_val, X_test, y_train, y_val, y_test):
    # Chuẩn hóa landmarks
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # Encode label
    le = LabelEncoder()
    y_train = le.fit_transform(y_train)
    y_val   = le.transform(y_val)
    y_test  = le.transform(y_test)

    # Sửa nhãn "dd" -> "đ"
    classes = ["đ" if c == "dd" else c for c in le.classes_]
    le.classes_ = np.array(classes)

    print(f"Số lớp: {len(le.classes_)} | Classes: {list(le.classes_)}")
    return X_train, X_val, X_test, y_train, y_val, y_test, scaler, le

# ============================================================
# 4. XÂY DỰNG MÔ HÌNH MLP
# ============================================================

def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(INPUT_DIM,)),

        layers.Dense(256, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.4),

        layers.Dense(128, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()
    return model

# ============================================================
# 5. TRAINING
# ============================================================

def train_model(model, X_train, y_train, X_val, y_val):
    cb = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True
        ),
        callbacks.ModelCheckpoint(
            BEST_MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb,
        verbose=1
    )

    return history

# ============================================================
# 6. ĐÁNH GIÁ MÔ HÌNH
# ============================================================

def evaluate_model(model, X_test, y_test, label_encoder):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy: {acc*100:.2f}%")

    y_pred = np.argmax(model.predict(X_test), axis=1)

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        digits=4
    ))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()

# ============================================================
# 7. VẼ TRAINING HISTORY
# ============================================================

def plot_history(history):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Train")
    plt.plot(history.history["val_accuracy"], label="Val")
    plt.title("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Train")
    plt.plot(history.history["val_loss"], label="Val")
    plt.title("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("training_history.png", dpi=300)
    plt.close()

# ============================================================
# 8. MAIN
# ============================================================

def main():
    setup_gpu()

    X_train, X_val, X_test, y_train, y_val, y_test = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test, scaler, le = preprocess_data(
        X_train, X_val, X_test, y_train, y_val, y_test
    )

    model = build_model(num_classes=len(le.classes_))
    history = train_model(model, X_train, y_train, X_val, y_val)

    evaluate_model(model, X_test, y_test, le)
    plot_history(history)

    # Lưu model & preprocessors
    model.save(MODEL_PATH)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)

    print("\n TRAINING HOÀN TẤT")

if __name__ == "__main__":
    main()
