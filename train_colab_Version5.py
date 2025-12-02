# train_colab_fixed.py
# Adapted train script (non-recursive image discovery inside first-level subfolders)
import os
import random
from pathlib import Path

import numpy as np
import cv2
from sklearn.model_selection import train_test_split

# patchify fallback (try import first)
try:
    from patchify import patchify
    _HAS_PATCHIFY = True
except Exception:
    _HAS_PATCHIFY = False

    def patchify(image, patch_shape, step):
        ph, pw, ch = patch_shape
        h, w = image.shape[0], image.shape[1]
        if image.ndim == 2:
            image = image[..., None]
        n_h = h // ph
        n_w = w // pw
        patches = np.zeros((n_h, n_w, 1, ph, pw, ch), dtype=image.dtype)
        for i in range(n_h):
            for j in range(n_w):
                patch = image[i*ph:(i+1)*ph, j*pw:(j+1)*pw, :ch]
                patches[i, j, 0] = patch
        return patches

import tensorflow as tf
from tensorflow.keras.callbacks import ModelCheckpoint, CSVLogger, ReduceLROnPlateau, EarlyStopping

# ----- Colab Drive mount helper -----


def mount_drive_if_colab():
    try:
        import google.colab
        from google.colab import drive
        drive.mount('/content/drive', force_remount=False)
        print("Google Drive mounted at /content/drive")
        return True
    except Exception:
        return False


IN_COLAB = mount_drive_if_colab()

# ----- User configuration -----
if IN_COLAB:
    DATA_DIR = "/content/drive/MyDrive/FRUIT-16K-output/FRUIT-16K"
    OUTPUT_DIR = "/content/drive/MyDrive/FRUIT-16K-output"
else:
    DATA_DIR = "./FRUIT-16K"
    OUTPUT_DIR = "./files"

MERGE_PREFIX = True   # True -> F_Banana + S_Banana => Banana
CREATE_OUTPUT_DIR = True

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----- Hyperparameters -----
hp = {
    "image_size": 200,
    "num_channels": 3,
    "patch_size": 25,
    "batch_size": 32,
    "lr": 1e-4,
    "num_epochs": 100,
    "num_layers": 12,
    "hidden_dim": 768,
    "mlp_dim": 3072,
    "num_heads": 12,
    "dropout_rate": 0.1,
}


def prepare_hp(class_names):
    hp["class_names"] = class_names
    hp["num_classes"] = len(class_names)
    hp["num_patches"] = (hp["image_size"] ** 2) // (hp["patch_size"] ** 2)
    hp["flat_patches_shape"] = (
        hp["num_patches"], hp["patch_size"] * hp["patch_size"] * hp["num_channels"])
    return hp


def discover_classes(dataset_root, merge_prefix=False, prefix_sep="_"):
    """
    Discover first-level subfolders under dataset_root (like F_Banana, S_Banana, ...)
    """
    p = Path(dataset_root)
    if not p.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")
    classes = sorted([d.name for d in p.iterdir() if d.is_dir()])
    if merge_prefix:
        merged = {}
        for c in classes:
            if prefix_sep in c:
                suffix = c.split(prefix_sep, 1)[1]
            else:
                suffix = c
            merged.setdefault(suffix, []).append(c)
        return sorted(list(merged.keys()))
    else:
        return classes


def create_dir(path):
    os.makedirs(path, exist_ok=True)


def gather_image_paths_one_level(root_dir, exts=None, ignore_hidden=True):
    """
    Gather image paths **only inside first-level subfolders** of root_dir.
    """
    if exts is None:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp")
    root = Path(root_dir)
    if not root.exists():
        return []
    result = []
    for subfolder in root.iterdir():
        if not subfolder.is_dir():
            continue
        for ext in exts:
            for img_path in subfolder.glob(f"*{ext}"):
                if ignore_hidden and img_path.name.startswith('.'):
                    continue
                result.append(str(img_path.resolve()))
    random.shuffle(result)
    return result


def load_data(root, split=0.1):
    images = gather_image_paths_one_level(root)
    if len(images) == 0:
        raise RuntimeError(
            f"No images found under {root}. Check dataset structure.")
    split_size = int(len(images) * split)
    train_x, valid_x = train_test_split(
        images, test_size=split_size, random_state=42)
    train_x, test_x = train_test_split(
        train_x, test_size=split_size, random_state=42)
    return train_x, valid_x, test_x


def find_label_name_from_path(path, class_names, prefix_sep="_"):
    p = Path(path).resolve()
    parts = list(p.parents)
    for folder in parts:
        name = folder.name
        if name in class_names:
            return name
        if prefix_sep in name:
            suff = name.split(prefix_sep, 1)[1]
            matches = [c for c in class_names if c.lower() == suff.lower()]
            if matches:
                return matches[0]
        matches = [c for c in class_names if c.lower() == name.lower()]
        if matches:
            return matches[0]
    return parts[-1].name if parts else None


def process_image_label(path):
    if isinstance(path, bytes):
        path = path.decode("utf-8")
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        patches = np.zeros(hp["flat_patches_shape"], dtype=np.float32)
        return patches, np.array(0, dtype=np.int32)

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (hp["image_size"], hp["image_size"]))
    image = image.astype(np.float32) / 255.0

    patch_shape = (hp["patch_size"], hp["patch_size"], hp["num_channels"])
    patches = patchify(image, patch_shape, hp["patch_size"])
    patches = patches.reshape(
        (-1, hp["patch_size"], hp["patch_size"], hp["num_channels"]))
    patches = patches.reshape(hp["flat_patches_shape"]).astype(np.float32)

    label_name = find_label_name_from_path(path, hp.get("class_names", []))
    if label_name is None or label_name not in hp.get("class_names", []):
        lowered = [c for c in hp.get("class_names", []) if c.lower() == (
            label_name or "").lower()]
        if lowered:
            label_name = lowered[0]
        else:
            return patches, np.array(0, dtype=np.int32)

    class_idx = np.array(hp["class_names"].index(label_name), dtype=np.int32)
    return patches, class_idx


def parse(path):
    patches, label = tf.numpy_function(
        process_image_label, [path], [tf.float32, tf.int32])
    patches.set_shape(hp["flat_patches_shape"])
    label_onehot = tf.one_hot(label, hp["num_classes"])
    label_onehot.set_shape(hp["num_classes"])
    return patches, label_onehot


def tf_dataset(images, batch=32):
    ds = tf.data.Dataset.from_tensor_slices(images)
    ds = ds.map(lambda p: parse(p), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.shuffle(1024, seed=42).batch(batch).prefetch(tf.data.AUTOTUNE)
    return ds


if __name__ == "__main__":
    print("DATA_DIR =", DATA_DIR)
    print("OUTPUT_DIR =", OUTPUT_DIR)

    classes = discover_classes(DATA_DIR, merge_prefix=MERGE_PREFIX)
    print("Discovered classes (final):", classes)
    prepare_hp(classes)

    if CREATE_OUTPUT_DIR:
        create_dir(OUTPUT_DIR)

    train_x, valid_x, test_x = load_data(DATA_DIR)
    print(
        f"Train: {len(train_x)} - Valid: {len(valid_x)} - Test: {len(test_x)}")

    train_ds = tf_dataset(train_x, batch=hp["batch_size"])
    valid_ds = tf_dataset(valid_x, batch=hp["batch_size"])

    # Build model
    from vit import ViT
    model = ViT(hp)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(hp["lr"], clipvalue=1.0),
        metrics=["acc"]
    )

    model_path = os.path.join(OUTPUT_DIR, "model.keras")
    csv_path = os.path.join(OUTPUT_DIR, "log.csv")

    callbacks = [
        ModelCheckpoint(model_path, monitor='val_loss',
                        verbose=1, save_best_only=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.1,
                          patience=10, min_lr=1e-10, verbose=1),
        CSVLogger(csv_path),
        EarlyStopping(monitor='val_loss', patience=50,
                      restore_best_weights=False),
    ]

    # To start training: uncomment the model.fit(...) line below
    # model.fit(train_ds, epochs=hp["num_epochs"], validation_data=valid_ds, callbacks=callbacks)
    print("Prepared datasets and model. Uncomment model.fit(...) to start training.")
