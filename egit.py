import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models

# 1. Veri setini oku
df = pd.read_csv("seismic-bumps.csv")
target_col = "class"

X_raw = df.drop(columns=[target_col])
y = df[target_col].astype(int).values

cat_cols = ["seismic", "seismoacoustic", "shift", "hazard"]
num_cols = [c for c in X_raw.columns if c not in cat_cols]

# 2. Train / Validation / Test ayirimi (veri sizintisini onlemek icin once bol)
X_train_full, X_test_raw, y_train_full, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=42, stratify=y
)
X_train_raw, X_val_raw, y_train, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.20, random_state=42, stratify=y_train_full
)

# 3. On isleme (sadece egitim verisine fit edilir)
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
X_train_cat = ohe.fit_transform(X_train_raw[cat_cols].astype(str))
X_val_cat = ohe.transform(X_val_raw[cat_cols].astype(str))
X_test_cat = ohe.transform(X_test_raw[cat_cols].astype(str))

scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train_raw[num_cols].astype(float))
X_val_num = scaler.transform(X_val_raw[num_cols].astype(float))
X_test_num = scaler.transform(X_test_raw[num_cols].astype(float))

X_train = np.hstack([X_train_num, X_train_cat])
X_val = np.hstack([X_val_num, X_val_cat])
X_test = np.hstack([X_test_num, X_test_cat])

# Dengesiz siniflar icin agirlik hesapla
classes = np.unique(y_train)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}

# 4. Sifirdan kurulan yapay sinir agi mimarisi (hazir agirlik yok)
tf.keras.utils.set_random_seed(42)
model = models.Sequential([
    layers.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.30),
    layers.Dense(32, activation="relu"),
    layers.BatchNormalization(),
    layers.Dropout(0.20),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=12, restore_best_weights=True
)

model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=32,
    class_weight=class_weight_dict,
    callbacks=[early_stop],
    verbose=1,
)

# 5. Test seti istatistiksel metrikleri
y_prob = model.predict(X_test, verbose=0).ravel()
y_pred = (y_prob >= 0.5).astype(int)

macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
class1_f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
mcc = matthews_corrcoef(y_test, y_pred)

print("\n=== TEST SETI SONUCLARI ===")
print(f"Macro F1     : {macro_f1:.4f}")
print(f"Weighted F1  : {weighted_f1:.4f}")
print(f"Class 1 F1   : {class1_f1:.4f}")
print(f"MCC          : {mcc:.4f}")
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print(
    "\nClassification Report:\n",
    classification_report(
        y_test, y_pred, target_names=["Sinif_0_Normal", "Sinif_1_Tehlikeli"], zero_division=0
    ),
)

# 6. Model ve on isleme nesnelerini kaydet
cat_categories = {col: list(ohe.categories_[i]) for i, col in enumerate(cat_cols)}
num_defaults = {col: float(X_train_raw[col].median()) for col in num_cols}

model.save("sismik_ysa_model.keras")
joblib.dump(
    {
        "ohe": ohe,
        "scaler": scaler,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_categories": cat_categories,
        "num_defaults": num_defaults,
        "metrics": {
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "class1_f1": float(class1_f1),
            "mcc": float(mcc),
        },
    },
    "on_isleme.joblib",
)
print("\nKaydedildi: sismik_ysa_model.keras ve on_isleme.joblib")