import json
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Flatten, BatchNormalization, Input
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam, AdamW
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import confusion_matrix, classification_report

OUT_DIR = "/home/inniang/project/mlp_mnist/results"
os.makedirs(OUT_DIR, exist_ok=True)


def check_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    print("TensorFlow version:", tf.__version__)
    print("Available GPUs:", gpus)
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except Exception as e:
            print("Could not set memory growth:", e)
    return len(gpus) > 0


def load_data():
    (X_train, y_train), (X_test, y_test) = mnist.load_data()
    X_train = X_train.reshape(60000, 784).astype("float32") / 255.0
    X_test = X_test.reshape(10000, 784).astype("float32") / 255.0

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)
    return X_train, y_train, X_test, y_test


def build_mlp(
    widths=(1024, 1024, 512),
    dropout=0.0,
    use_bn=False,
    lr=1e-3,
    weight_decay=0.0,
    label_smoothing=0.0,
):
    model = Sequential()
    model.add(Input(shape=(784,)))
    for w in widths:
        model.add(Dense(w, activation=None if use_bn else "relu"))
        if use_bn:
            model.add(BatchNormalization())
            model.add(tf.keras.layers.Activation("relu"))
        if dropout > 0.0:
            model.add(Dropout(dropout))
    model.add(Dense(10, activation="softmax"))

    if weight_decay > 0.0:
        opt = AdamW(learning_rate=lr, weight_decay=weight_decay)
    else:
        opt = Adam(learning_rate=lr)

    loss_fn = tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)
    model.compile(optimizer=opt, loss=loss_fn, metrics=["accuracy"])
    return model


def smoothness_metrics(history):
    val_loss = np.array(history["val_loss"])
    tr_loss = np.array(history["loss"])
    diffs = np.diff(val_loss)
    val_tv = float(np.mean(np.abs(diffs))) if len(diffs) > 0 else 0.0
    val_upward = float(np.sum(np.maximum(0.0, diffs))) if len(diffs) > 0 else 0.0
    best_idx = int(np.argmin(val_loss))
    gap_at_best = float(val_loss[best_idx] - tr_loss[best_idx])
    gap_at_end = float(val_loss[-1] - tr_loss[-1])
    return {
        "best_epoch": best_idx + 1,
        "best_val_loss": float(val_loss[best_idx]),
        "best_val_acc": float(history["val_accuracy"][best_idx]),
        "final_val_loss": float(val_loss[-1]),
        "val_loss_tv": val_tv,
        "val_loss_upward_sum": val_upward,
        "gap_at_best": gap_at_best,
        "gap_at_end": gap_at_end,
    }


def plot_single_run(name, slug, history, cm, test_acc, test_loss):
    epochs = range(1, len(history["loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(epochs, history["loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title(f"{name}\nLoss (Test Loss: {test_loss:.4f})")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["accuracy"], label="Train Acc", linewidth=2)
    axes[1].plot(epochs, history["val_accuracy"], label="Val Acc", linewidth=2)
    axes[1].set_title(f"{name}\nAccuracy (Test Acc: {test_acc:.4f})")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Confusion matrix
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[2], cbar=False)
    axes[2].set_title(f"Confusion Matrix ({name})")
    axes[2].set_xlabel("Predicted")
    axes[2].set_ylabel("True")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, f"{slug}.png"), dpi=150)
    plt.close(fig)


def run_experiment(cfg, X_train, y_train, X_test, y_test):
    print("\n" + "=" * 70)
    print(f"Running: {cfg['name']}")
    print("=" * 70)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)

    model = build_mlp(
        widths=cfg["widths"],
        dropout=cfg["dropout"],
        use_bn=cfg.get("use_bn", False),
        lr=cfg["lr"],
        weight_decay=cfg.get("weight_decay", 0.0),
        label_smoothing=cfg.get("label_smoothing", 0.0),
    )
    params = model.count_params()
    print(f"Parameters: {params:,}")

    callbacks = []
    if cfg.get("early_stopping", False):
        callbacks.append(
            EarlyStopping(
                monitor="val_loss",
                patience=cfg.get("es_patience", 5),
                restore_best_weights=True,
                verbose=1,
            )
        )
    if cfg.get("reduce_lr", False):
        callbacks.append(
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=2,
                min_lr=1e-5,
                verbose=1,
            )
        )

    t0 = time.time()
    hist = model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=cfg.get("epochs", 30),
        batch_size=cfg.get("batch_size", 128),
        callbacks=callbacks,
        verbose=2,
    )
    elapsed = time.time() - t0

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Time: {elapsed:.1f}s")
    print(report)

    history_dict = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    smooth = smoothness_metrics(history_dict)
    plot_single_run(cfg["name"], cfg["slug"], history_dict, cm, test_acc, test_loss)

    return {
        "name": cfg["name"],
        "slug": cfg["slug"],
        "params": int(params),
        "epochs_run": len(history_dict["loss"]),
        "time_sec": round(elapsed, 2),
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "smoothness": smooth,
        "history": history_dict,
    }


def plot_comparison(results):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for r in results:
        ep = range(1, len(r["history"]["val_loss"]) + 1)
        axes[0].plot(ep, r["history"]["val_loss"], label=f"{r['name']} (test={r['test_acc']*100:.2f}%)", linewidth=2)
        axes[1].plot(ep, r["history"]["loss"], label=r["name"], linewidth=2)

    axes[0].set_title("Validation Loss Across Ablations")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Val Loss")
    axes[0].set_ylim(0, 0.25)
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Training Loss Across Ablations")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Train Loss")
    axes[1].set_ylim(0, 0.25)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ablation_comparison.png"), dpi=150)
    plt.close(fig)


def main():
    has_gpu = check_gpu()
    if not has_gpu:
        print("WARNING: No GPU detected!")

    X_train, y_train, X_test, y_test = load_data()

    experiments = [
        {
            "slug": "step1_baseline",
            "name": "Step 1: Baseline (no dropout)",
            "widths": (1024, 1024, 512),
            "dropout": 0.0,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "early_stopping": False,
            "epochs": 30,
        },
        {
            "slug": "step2_dropout",
            "name": "Step 2: Dropout 0.3",
            "widths": (1024, 1024, 512),
            "dropout": 0.3,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "early_stopping": False,
            "epochs": 30,
        },
        {
            "slug": "step3_early_stopping",
            "name": "Step 3: + Early Stopping",
            "widths": (1024, 1024, 512),
            "dropout": 0.3,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "early_stopping": True,
            "es_patience": 5,
            "epochs": 30,
        },
        {
            "slug": "step4_lr_5e4",
            "name": "Step 4: Dropout + LR=5e-4",
            "widths": (1024, 1024, 512),
            "dropout": 0.3,
            "lr": 5e-4,
            "weight_decay": 0.0,
            "early_stopping": True,
            "es_patience": 5,
            "epochs": 30,
        },
        {
            "slug": "step5_weight_decay",
            "name": "Step 5: Dropout + WD=1e-4",
            "widths": (1024, 1024, 512),
            "dropout": 0.3,
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "early_stopping": True,
            "es_patience": 5,
            "epochs": 30,
        },
        {
            "slug": "step6_reduced_width",
            "name": "Step 6: Reduced Width (512-256-128)",
            "widths": (512, 256, 128),
            "dropout": 0.3,
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "early_stopping": True,
            "es_patience": 5,
            "epochs": 30,
        },
        {
            "slug": "step7_bn_reducelr",
            "name": "Step 7: Reduced Width + BN + ReduceLR",
            "widths": (512, 256, 128),
            "dropout": 0.3,
            "use_bn": True,
            "lr": 5e-4,
            "weight_decay": 1e-4,
            "early_stopping": True,
            "es_patience": 6,
            "reduce_lr": True,
            "epochs": 40,
        },
    ]

    results = []
    for cfg in experiments:
        res = run_experiment(cfg, X_train, y_train, X_test, y_test)
        results.append(res)

    plot_comparison(results)

    summary_path = os.path.join(OUT_DIR, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 95)
    print(f"{'Experiment':<38} {'Params':>9} {'Ep':>3} {'TestAcc':>8} {'TestLoss':>9} {'ValTV':>8} {'ValUp':>8} {'GapEnd':>8}")
    print("-" * 95)
    for r in results:
        s = r["smoothness"]
        print(
            f"{r['name']:<38} {r['params']:>9,} {r['epochs_run']:>3d} "
            f"{r['test_acc']*100:>7.2f}% {r['test_loss']:>9.4f} "
            f"{s['val_loss_tv']:>8.4f} {s['val_loss_upward_sum']:>8.4f} {s['gap_at_end']:>8.4f}"
        )
    print("=" * 95)


if __name__ == "__main__":
    main()
