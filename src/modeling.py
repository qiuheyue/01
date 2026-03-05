from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


FEATURE_COLUMNS = [
    "district",
    "area_sqm",
    "rooms",
    "halls",
    "bathrooms",
    "floor_level",
    "total_floors",
    "house_age",
    "Orientation",
]


@dataclass
class ModelBundle:
    unit_price_model: Pipeline
    total_price_model: Pipeline
    metrics: dict


def _build_pipeline() -> Pipeline:
    cat_cols = ["district", "floor_level", "Orientation"]
    num_cols = ["area_sqm", "rooms", "halls", "bathrooms", "total_floors", "house_age"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols),
        ]
    )

    model = RandomForestRegressor(n_estimators=300, random_state=42)
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def train_models(df: pd.DataFrame) -> ModelBundle:
    usable = df.dropna(subset=FEATURE_COLUMNS + ["unit_price", "total_price"])
    if len(usable) < 20:
        raise ValueError("可用于训练的数据过少（至少需要20条）。")

    x = usable[FEATURE_COLUMNS]
    y_unit = usable["unit_price"]
    y_total = usable["total_price"]

    x_train, x_test, y_unit_train, y_unit_test, y_total_train, y_total_test = train_test_split(
        x, y_unit, y_total, test_size=0.2, random_state=42
    )

    unit_pipe = _build_pipeline()
    total_pipe = _build_pipeline()

    unit_pipe.fit(x_train, y_unit_train)
    total_pipe.fit(x_train, y_total_train)

    pred_unit = unit_pipe.predict(x_test)
    pred_total = total_pipe.predict(x_test)

    metrics = {
        "unit_mae": float(mean_absolute_error(y_unit_test, pred_unit)),
        "unit_r2": float(r2_score(y_unit_test, pred_unit)),
        "total_mae": float(mean_absolute_error(y_total_test, pred_total)),
        "total_r2": float(r2_score(y_total_test, pred_total)),
        "train_size": int(len(x_train)),
        "test_size": int(len(x_test)),
    }

    return ModelBundle(unit_price_model=unit_pipe, total_price_model=total_pipe, metrics=metrics)


def predict_price(bundle: ModelBundle, features: dict) -> tuple[float, float]:
    x = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    unit_price = float(bundle.unit_price_model.predict(x)[0])
    total_price = float(bundle.total_price_model.predict(x)[0])
    return unit_price, total_price
