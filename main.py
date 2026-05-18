import os
import kagglehub
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
)
import time
import json
from itertools import product
from codecarbon import OfflineEmissionsTracker
from training_strategies import (
    PruningStrategy,
    DataVolume,
    ARCHITECTURES,
    SEEDS,
    TestTrainSplits,
)


# GPU check
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    print(f"GPU available: {[g.name for g in gpus]}")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
else:
    print("No GPU found, using CPU")

# Download datasets
adult_income_dataset = kagglehub.dataset_download("wenruliu/adult-income-dataset")
compass_dataset = kagglehub.dataset_download("danofer/compass")
heart_disease_cleveland_dataset = kagglehub.dataset_download(
    "ritwikb3/heart-disease-cleveland"
)

adult_income_path = os.path.join(adult_income_dataset, "adult.csv")
compass_path = os.path.join(
    compass_dataset,
    "propublicaCompassRecividism_data_fairml.csv",
    "propublica_data_for_fairml.csv",
)
heart_disease_cleveland_path = os.path.join(
    heart_disease_cleveland_dataset, "Heart_disease_cleveland_new.csv"
)


# May need to add some more data cleaning steps here.
adult_income_df = pd.read_csv(adult_income_path)
compass_df = pd.read_csv(compass_path)
heart_disease_cleveland_df = pd.read_csv(heart_disease_cleveland_path)


def clean_adult_income(df: pd.DataFrame) -> pd.DataFrame:
    "Map the string income target to binary: <=50K -> 0, >50K -> 1."
    df = df.copy()
    df["income"] = df["income"].str.strip().map({"<=50K": 0, ">50K": 1})
    df = df.dropna(subset=["income"])
    df["income"] = df["income"].astype(int)
    return df


adult_income_df = clean_adult_income(adult_income_df)

# Main experiment loop
DATASETS: dict[str, tuple[pd.DataFrame, str]] = {
    "adult_income": (adult_income_df, "income"),
    "compass": (compass_df, "Two_yr_Recidivism"),
    "heart_disease": (heart_disease_cleveland_df, "target"),
}


def prepare_dataset(
    df: pd.DataFrame, target_column: str
) -> tuple[np.ndarray, np.ndarray]:
    "One-hot encode categoricals, split features/target, scale features."
    df = df.copy().dropna()  # Need to handle NaN better
    y = df[target_column].values.astype(np.float32)
    df = df.drop(columns=[target_column])

    cat_cols = df.select_dtypes(include=["object", "str"]).columns.tolist()
    num_cols = df.select_dtypes(exclude=["object", "str"]).columns.tolist()

    # One-hot encode categorical columns
    if cat_cols:
        encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
        encoded = encoder.fit_transform(df[cat_cols])
        X = np.hstack([df[num_cols].values, encoded]).astype(np.float32)
    else:
        X = df[num_cols].values.astype(np.float32)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)
    return X, y


def build_mlp(input_dim: int, n_layers: int) -> tf.keras.Model:
    "Build a binary MLP with *n_layers* hidden layers (128 units each)."
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for _ in range(n_layers):
        model.add(tf.keras.layers.Dense(128, activation="relu"))
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def prune_dataset(
    X: np.ndarray,
    y: np.ndarray,
    volume: float,
    strategy: PruningStrategy,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    "Return a subset of (X, y) according to volume and pruning strategy."
    if volume >= 1.0:
        return X, y

    n_keep = max(1, int(len(X) * volume))
    rng = np.random.RandomState(seed)

    if strategy == PruningStrategy.RANDOM:
        # Uniformly random selection
        idx = rng.choice(len(X), size=n_keep, replace=False)
    elif strategy == PruningStrategy.STATIC:
        # Deterministic: keep the first n_keep samples (after a fixed shuffle
        # seeded once so it is the same across runs for the same seed)
        perm = rng.permutation(len(X))
        idx = np.sort(perm[:n_keep])
    else:
        raise ValueError(f"Unknown strategy {strategy}")

    return X[idx], y[idx]


def run_experiments() -> None:

    # Pre-compute dataset features once per dataset
    prepared = {
        ds_name: (*prepare_dataset(df, target_col),)
        for ds_name, (df, target_col) in DATASETS.items()
    }

    results = []
    configs = product(
        DATASETS, ARCHITECTURES.items(), DataVolume, PruningStrategy, SEEDS
    )

    for ds_name, (arch_name, n_layers), volume, strategy, seed in configs:
        X_all, y_all = prepared[ds_name]

        print(
            f"- {ds_name} | {arch_name} | vol={volume.value:.0%} | {strategy.value} | seed={seed}"
        )

        tf.keras.utils.set_random_seed(seed)

        X_train, X_test, y_train, y_test = train_test_split(
            X_all, y_all, test_size=TestTrainSplits.TEST.value, random_state=seed
        )
        X_train_p, y_train_p = prune_dataset(
            X_train, y_train, volume.value, strategy, seed
        )

        model = build_mlp(X_train_p.shape[1], n_layers)
        tracker = OfflineEmissionsTracker(
            log_level="error",
            save_to_file=False,
            country_iso_code="DEU",
        )
        tracker.start()
        t0 = time.time()
        history = model.fit(
            X_train_p,
            y_train_p,
            epochs=50,
            batch_size=64,
            validation_split=0.1,
            verbose=0,
        )
        train_time = time.time() - t0
        tracker.stop()
        emissions_data = tracker.final_emissions_data

        test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

        # Compute additional classification metrics
        y_pred_proba = model.predict(X_test, verbose=0).squeeze()
        # threshold at 0.5 converts it to 0 or 1
        y_pred = (y_pred_proba >= 0.5).astype(int)
        y_test_int = y_test.astype(int)

        precision = precision_score(y_test_int, y_pred, zero_division=0)
        recall = recall_score(y_test_int, y_pred, zero_division=0)
        f1 = f1_score(y_test_int, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test_int, y_pred_proba)
        conf_matrix = confusion_matrix(y_test_int, y_pred).tolist()

        results.append(
            {
                "training_strategies": {
                    "dataset": ds_name,
                    "architecture": arch_name,
                    "n_layers": n_layers,
                    "strategy": strategy.value,
                    "seed": seed,
                    "volume": volume.value,
                    "train_samples": len(X_train_p),
                    "test_samples": len(X_test),
                },
                "prediction_metrics": {
                    "test_loss": float(test_loss),
                    "test_accuracy": float(test_acc),
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1_score": float(f1),
                    "roc_auc": float(roc_auc),
                    "confusion_matrix": conf_matrix,
                    "train_time_s": round(train_time, 3),
                    "final_train_loss": float(history.history["loss"][-1]),
                    "final_val_loss": float(history.history["val_loss"][-1]),
                },
                "energy_consumption": {**emissions_data.values},
            }
        )
        print(
            f"acc={test_acc:.4f}  loss={test_loss:.4f} time={train_time:.1f}s  train_n={len(X_train_p)}"
        )

    # Save results
    with open("experiment_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved {len(results)} experiment results to experiment_results.json")


def main():
    print("Green AI: MLP Experiment Runner")
    runs_count = (
        len(DATASETS)
        * len(ARCHITECTURES)
        * len(DataVolume)
        * len(PruningStrategy)
        * len(SEEDS)
    )
    print(
        f"Configurations: {len(DATASETS)} datasets X "
        f"{len(ARCHITECTURES)} architectures X "
        f"{len(DataVolume)} volumes X "
        f"{len(PruningStrategy)} strategies X "
        f"{len(SEEDS)} seeds = "
        f"{runs_count} runs"
    )
    assert runs_count == 270  # Comment this out if using subset
    run_experiments()


if __name__ == "__main__":
    main()
