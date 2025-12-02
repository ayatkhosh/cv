# test_colab.py
# Evaluation for Colab/Drive. Uses same DATA_DIR and OUTPUT_DIR defaults as train_colab.py
# Run: python test_colab.py
import os
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from train_colab import discover_classes, prepare_hp, load_data, tf_dataset, process_image_label, DATA_DIR, OUTPUT_DIR, MERGE_PREFIX, hp
from vit import ViT

BATCH_SIZE = 16
MODEL_PATH = os.path.join(OUTPUT_DIR, "model.keras")
OUT_DIR = os.path.join(OUTPUT_DIR, "eval")
os.makedirs(OUT_DIR, exist_ok=True)

def evaluate_model():
    classes = discover_classes(DATA_DIR, merge_prefix=MERGE_PREFIX)
    print("Classes:", classes)
    prepare_hp(classes)

    train_x, valid_x, test_x = load_data(DATA_DIR)
    print(f"Train: {len(train_x)} - Valid: {len(valid_x)} - Test: {len(test_x)}")

    model = ViT(hp)
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    model.load_weights(MODEL_PATH)
    model.compile(
        loss=tf.keras.losses.CategoricalCrossentropy(from_logits=False),
        optimizer=tf.keras.optimizers.Adam(hp["lr"]),
        metrics=["acc"]
    )

    y_true = []
    y_pred = []
    filenames = []

    for p in test_x:
        patches, label_idx = process_image_label(p)
        patches = np.expand_dims(patches, axis=0)
        preds = model.predict(patches, verbose=0)
        pred_idx = int(np.argmax(preds, axis=1)[0])
        true_idx = int(label_idx)
        y_true.append(true_idx)
        y_pred.append(pred_idx)
        filenames.append(p)

    class_names = hp["class_names"]
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("Classification Report:\n", report)

    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    print(f"F1 Macro: {f1_macro:.4f}, F1 Weighted: {f1_weighted:.4f}")

    cm = confusion_matrix(y_true, y_pred)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path)
    print("Saved confusion matrix to", cm_path)

    preds_df = pd.DataFrame({"filename": filenames, "true_label": [class_names[i] for i in y_true],
                             "pred_label": [class_names[i] for i in y_pred]})
    preds_csv = os.path.join(OUT_DIR, "predictions.csv")
    preds_df.to_csv(preds_csv, index=False)
    print("Saved predictions to", preds_csv)

if __name__ == "__main__":
    evaluate_model()