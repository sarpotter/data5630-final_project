from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import pandas as pd
import numpy as np
import plotly.graph_objects as go


def prep_data(df, date_column, target_column):
    df = df.copy()

    df[date_column] = pd.to_datetime(df[date_column], errors='coerce')
    df[target_column] = pd.to_numeric(df[target_column], errors='coerce')

    df = df.dropna(subset=[date_column, target_column])
    df = df.sort_values(date_column)

    df = df.drop_duplicates(subset=[date_column])

    df.set_index(date_column, inplace=True)

    return df[target_column]

def split_data(series, forecast_horizon):

    if len(series) <= forecast_horizon:
        raise ValueError(
            "Not enough observations for the selected forecast horizon."
        )

    train = series.iloc[:-forecast_horizon]
    test = series.iloc[-forecast_horizon:]

    return train, test

def holt_winters_forecast(train, forecast_horizon, periods=12):
    if len(train) < 2 * periods:
        raise ValueError(
            f"Holt-Winters requires at least {2 * periods} "
            "training observations for this seasonal period."
        )

    model = ExponentialSmoothing(
        train,
        trend="add",
        seasonal="add",
        seasonal_periods=periods
    )

    fitted_model = model.fit()

    forecast = fitted_model.forecast(forecast_horizon)

    return forecast

def arima_forecast(train, forecast_horizon):
    model = ARIMA(
        train,
        order=(1, 1, 1)
    )

    fitted_model = model.fit()
    forecast = fitted_model.forecast(steps=forecast_horizon)

    return forecast

def sarima_forecast(train, forecast_horizon, seasonal_period):
    if len(train) < 2 * seasonal_period:
        raise ValueError(
            f"SARIMA requires at least {2 * seasonal_period} "
            f"training observations for seasonal period {seasonal_period}."
        )

    model = SARIMAX(
        train,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, seasonal_period),
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)
    forecast = fitted_model.forecast(steps=forecast_horizon)

    return forecast

def create_features(series):

    df = pd.DataFrame({"target": series})

    # Lag features
    for lag in [1, 2, 3, 6, 12]:
        df[f"lag_{lag}"] = df["target"].shift(lag)

    # Rolling averages (shift first to avoid using the current target)
    df["rolling_mean_3"] = (
        df["target"].shift(1).rolling(3).mean()
    )

    df["rolling_mean_12"] = (
        df["target"].shift(1).rolling(12).mean()
    )

    return df.dropna()

from sklearn.ensemble import RandomForestRegressor

def random_forest_forecast(train, forecast_horizon):
    features = create_features(train)

    if len(features) == 0:
        raise ValueError(
            "Not enough training observations for Random Forest. "
            "At least 13 observations are required."
        )

    X_train = features.drop(columns=["target"])
    y_train = features["target"]

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Recursively generate future predictions
    history = list(train.values)
    forecasts = []

    for _ in range(forecast_horizon):

        row = {}

        for lag in [1, 2, 3, 6, 12]:
            row[f"lag_{lag}"] = history[-lag]

        row["rolling_mean_3"] = np.mean(history[-3:])
        row["rolling_mean_12"] = np.mean(history[-12:])

        X_future = pd.DataFrame([row])

        prediction = model.predict(X_future)[0]

        forecasts.append(prediction)
        history.append(prediction)

    return pd.Series(forecasts)

def gradient_boosting_forecast(train, forecast_horizon):
    features = create_features(train)

    if len(features) == 0:
        raise ValueError(
            "Not enough training observations for Gradient Boosting. "
            "At least 13 observations are required."
        )

    X_train = features.drop(columns=["target"])
    y_train = features["target"]

    model = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    model.fit(X_train, y_train)

    history = list(train.values)
    forecasts = []

    for _ in range(forecast_horizon):
        row = {}

        for lag in [1, 2, 3, 6, 12]:
            row[f"lag_{lag}"] = history[-lag]

        row["rolling_mean_3"] = np.mean(history[-3:])
        row["rolling_mean_12"] = np.mean(history[-12:])

        X_future = pd.DataFrame([row])
        prediction = model.predict(X_future)[0]

        forecasts.append(prediction)
        history.append(prediction)

    return pd.Series(forecasts)

def evaluate_forecast(actual, forecast):

    rmse = np.sqrt(
        mean_squared_error(actual, forecast)
    )

    mae = mean_absolute_error(actual, forecast)

    mape = mean_absolute_percentage_error(
        actual, forecast
    ) * 100

    return {
        "RMSE": rmse,
        "MAE": mae,
        "MAPE (%)": mape
    }

def run_forecasts(train, test, algos, periods=12):

    results = {}
    metrics = {}

    horizon = len(test)

    for algo in algos:

        if algo == "holt_winters":
            forecast = holt_winters_forecast(
                train, horizon, periods
            )
        elif algo == "random_forest":
            forecast = random_forest_forecast(
                train, horizon
            )
        elif algo == "gradient_boosting":
            forecast = gradient_boosting_forecast(
                train, horizon
            )
        elif algo == "arima":
            forecast = arima_forecast(
                train, horizon
            )
        elif algo == "sarima":
            forecast = sarima_forecast(
                train, horizon, periods
            )

        forecast.index = test.index

        results[algo] = forecast

        metrics[algo] = evaluate_forecast(
            test, forecast
        )

    return results, pd.DataFrame(metrics).T

def draw_graph(train, test, forecast, model_name, target_column):
    fig = go.Figure()

    # Training data
    fig.add_trace(go.Scatter(
        x=train.index,
        y=train.values,
        mode="lines",
        name="Training Data"
    ))

    # Actual test data
    fig.add_trace(go.Scatter(
        x=test.index,
        y=test.values,
        mode="lines",
        name="Actual"
    ))

    # Forecast
    fig.add_trace(go.Scatter(
        x=forecast.index,
        y=forecast.values,
        mode="lines",
        name="Forecast",
        line=dict(dash="dash")
    ))

    fig.update_layout(
        title=model_name.replace("_", " ").title(),
        xaxis_title="Date",
        yaxis_title=target_column,
        hovermode="x unified",
        template="plotly_dark"
    )

    return fig