from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Conv2D,
    Dense,
    Flatten,
    Input,
    MaxPooling2D,
)


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TRAINING_DATA = BASE_DIR / "Dataset" / "FloodDataset.csv"
DEFAULT_FORECAST_DATA = BASE_DIR / "Dataset" / "testData.csv"

st.set_page_config(page_title="Flood Forecasting", page_icon="🌧️", layout="wide")
st.title("Flood Forecasting")
st.caption("Train and evaluate the forecasting models, then predict water levels from a CSV.")


def read_csv_upload(uploaded_file):
    if uploaded_file is None:
        return None
    return pd.read_csv(uploaded_file)


def get_training_arrays(dataset):
    if dataset.shape[1] < 4:
        raise ValueError(
            "The training CSV needs two metadata columns, at least one feature, "
            "and a target column as its last column."
        )

    feature_columns = list(dataset.columns[2:-1])
    target_column = dataset.columns[-1]
    numeric = dataset.loc[:, feature_columns + [target_column]].apply(
        pd.to_numeric, errors="coerce"
    )
    numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(0)
    if len(numeric) < 5:
        raise ValueError("The training CSV needs at least five rows.")

    return (
        numeric.loc[:, feature_columns].to_numpy(dtype=np.float64),
        numeric.loc[:, target_column].to_numpy(dtype=np.float64).reshape(-1, 1),
        feature_columns,
        target_column,
    )


def build_ffnn(feature_count):
    model = Sequential(
        [
            Input(shape=(feature_count,)),
            Dense(32),
            Dense(16, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def build_extension_cnn(feature_count):
    model = Sequential(
        [
            Input(shape=(feature_count, 1, 1)),
            Conv2D(32, (1, 1), activation="relu"),
            MaxPooling2D(pool_size=(1, 1)),
            Conv2D(16, (1, 1), activation="relu"),
            MaxPooling2D(pool_size=(1, 1)),
            Flatten(),
            Dense(28, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def evaluate_predictions(model, features, actual, y_scaler, is_cnn=False):
    model_input = (
        features.reshape(features.shape[0], features.shape[1], 1, 1)
        if is_cnn
        else features
    )
    scaled_predictions = np.abs(model.predict(model_input, verbose=0))
    predictions = y_scaler.inverse_transform(scaled_predictions).ravel()
    actual_values = y_scaler.inverse_transform(actual).ravel()
    mse = mean_squared_error(actual_values, predictions)
    rmse = float(np.sqrt(mse))
    return {
        "predictions": predictions,
        "actual": actual_values,
        "mse": float(mse),
        "rmse": rmse,
        "accuracy": max(0.0, min(100.0, 100.0 - rmse)),
    }


train_tab, forecast_tab = st.tabs(["Train & evaluate", "Forecast"])

with train_tab:
    st.subheader("Train and compare models")
    training_upload = st.file_uploader(
        "Training CSV (target must be the last column)",
        type=["csv"],
        key="training_csv",
    )
    if training_upload is None and DEFAULT_TRAINING_DATA.is_file():
        st.caption("Using the bundled Dataset/FloodDataset.csv unless you upload another file.")
        training_dataset = pd.read_csv(DEFAULT_TRAINING_DATA)
    elif training_upload is not None:
        training_dataset = read_csv_upload(training_upload)
    else:
        training_dataset = None
        st.info("Upload a training CSV to get started.")

    epochs = st.slider("Maximum training epochs", min_value=1, max_value=80, value=80)
    if st.button("Train both models", type="primary", disabled=training_dataset is None):
        try:
            features, targets, feature_columns, target_column = get_training_arrays(
                training_dataset
            )
            x_train, x_test, y_train, y_test = train_test_split(
                features, targets, test_size=0.2, random_state=42
            )
            x_scaler = MinMaxScaler()
            y_scaler = MinMaxScaler()
            x_train = x_scaler.fit_transform(x_train)
            x_test = x_scaler.transform(x_test)
            y_train = y_scaler.fit_transform(y_train)
            y_test = y_scaler.transform(y_test)

            tf.keras.utils.set_random_seed(42)
            with st.spinner("Training the FFNN model..."):
                ffnn = build_ffnn(len(feature_columns))
                ffnn.fit(
                    x_train,
                    y_train,
                    epochs=epochs,
                    batch_size=2,
                    validation_data=(x_test, y_test),
                    callbacks=[
                        EarlyStopping(
                            monitor="val_loss", patience=8, restore_best_weights=True
                        )
                    ],
                    verbose=0,
                )

            tf.keras.utils.set_random_seed(42)
            with st.spinner("Training the Extension CNN2D model..."):
                cnn = build_extension_cnn(len(feature_columns))
                cnn.fit(
                    x_train.reshape(x_train.shape[0], x_train.shape[1], 1, 1),
                    y_train,
                    epochs=epochs,
                    batch_size=2,
                    validation_data=(
                        x_test.reshape(x_test.shape[0], x_test.shape[1], 1, 1),
                        y_test,
                    ),
                    callbacks=[
                        EarlyStopping(
                            monitor="val_loss", patience=8, restore_best_weights=True
                        )
                    ],
                    verbose=0,
                )

            results = {
                "FFNN": evaluate_predictions(ffnn, x_test, y_test, y_scaler),
                "Extension CNN2D": evaluate_predictions(
                    cnn, x_test, y_test, y_scaler, is_cnn=True
                ),
            }
            st.session_state["flood_forecasting"] = {
                "ffnn": ffnn,
                "cnn": cnn,
                "x_scaler": x_scaler,
                "y_scaler": y_scaler,
                "feature_columns": feature_columns,
                "target_column": target_column,
                "results": results,
            }
        except (ValueError, KeyError) as error:
            st.error(str(error))

    state = st.session_state.get("flood_forecasting")
    if state:
        metrics = pd.DataFrame(
            {
                name: {
                    "MSE": result["mse"],
                    "RMSE": result["rmse"],
                    "Accuracy": result["accuracy"],
                }
                for name, result in state["results"].items()
            }
        )
        st.subheader("Test-set metrics")
        st.dataframe(metrics, use_container_width=True)
        st.caption(
            "Accuracy follows the original project formula: max(0, 100 − RMSE)."
        )
        chart_data = pd.DataFrame(
            {
                "Actual": state["results"]["FFNN"]["actual"],
                "FFNN": state["results"]["FFNN"]["predictions"],
                "Extension CNN2D": state["results"]["Extension CNN2D"]["predictions"],
            }
        )
        st.line_chart(chart_data)
        st.success(
            f"Models are ready to forecast. Target column: {state['target_column']}."
        )

with forecast_tab:
    st.subheader("Forecast water levels")
    state = st.session_state.get("flood_forecasting")
    if state is None:
        st.info("Train the models in the first tab before forecasting.")
    else:
        forecast_upload = st.file_uploader(
            "Forecast CSV (must include the training feature columns)",
            type=["csv"],
            key="forecast_csv",
        )
        if forecast_upload is None and DEFAULT_FORECAST_DATA.is_file():
            st.caption("Using the bundled Dataset/testData.csv unless you upload another file.")
            forecast_dataset = pd.read_csv(DEFAULT_FORECAST_DATA)
        elif forecast_upload is not None:
            forecast_dataset = read_csv_upload(forecast_upload)
        else:
            forecast_dataset = None
            st.info("Upload a forecast CSV.")

        model_name = st.radio(
            "Model",
            ["Extension CNN2D", "FFNN"],
            horizontal=True,
        )
        if st.button("Generate forecast", type="primary", disabled=forecast_dataset is None):
            feature_columns = state["feature_columns"]
            missing = [
                column for column in feature_columns if column not in forecast_dataset
            ]
            if missing:
                st.error("CSV is missing feature columns: " + ", ".join(missing))
            else:
                values = forecast_dataset.loc[:, feature_columns].apply(
                    pd.to_numeric, errors="coerce"
                )
                values = values.replace([np.inf, -np.inf], np.nan).fillna(0)
                scaled = state["x_scaler"].transform(values.to_numpy(dtype=np.float64))
                model = (
                    state["cnn"]
                    if model_name == "Extension CNN2D"
                    else state["ffnn"]
                )
                model_input = (
                    scaled.reshape(scaled.shape[0], scaled.shape[1], 1, 1)
                    if model_name == "Extension CNN2D"
                    else scaled
                )
                predictions = np.abs(model.predict(model_input, verbose=0))
                predictions = state["y_scaler"].inverse_transform(predictions).ravel()
                output = forecast_dataset.copy()
                output["Forecasted water level"] = predictions
                st.dataframe(output, use_container_width=True)
                st.download_button(
                    "Download forecast CSV",
                    data=output.to_csv(index=False).encode("utf-8"),
                    file_name="flood_forecast.csv",
                    mime="text/csv",
                )

st.divider()
st.caption(
    "Federated model upload is not enabled in this web app. The original TCP server "
    "uses a localhost-only connection and needs a separately secured online API."
)
