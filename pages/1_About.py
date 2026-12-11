import streamlit as st

st.set_page_config(
    page_title="About | Forecasting Magic",
    page_icon=":crystal_ball:",
    layout="wide"
)

st.title("About Forecasting Magic")

st.write("""
Welcome to Forecasting Magic!

This application allows users to upload time-series data, select a
target variable, run multiple forecasting models, and compare their
predictive performance.

You can use your own CSV file or experiment with the included sample
datasets.
""")

# HOW TO USE
st.header("Behind the Magic: How to Use This Application")

st.markdown("""
1. **Upload your data:** Upload a CSV file or select one of the sample datasets.
2. **Select your variables:** Choose the column containing dates and the
   numeric variable you want to forecast.
3. **Choose a forecast horizon:** Specify how many future observations
   you want the models to predict.
4. **Select forecasting models:** Choose one or more econometric or
   machine learning models.
5. **Run the forecasts:** Compare model performance using the metrics
   table and actual-versus-forecast plots.
""")

# DATA
st.header("Dataset and Data Preparation")

st.markdown("""
Users may upload their own CSV files or use data from two sample datasets:

- **Airline Passengers:** A sample time series of airline passenger
  numbers, useful for exploring trend and seasonality.
- **US Macro Data:** A quarterly macroeconomic dataset that can be
  used to explore forecasting on economic time series.

Before forecasting, the application:

- Converts the selected date column into a datetime format.
- Sorts observations chronologically.
- Removes duplicate dates, keeping the first occurrence.
- Removes rows with missing dates or missing values in the selected
  target variable.
- Allows users to filter the dataset to a specific date range.

Only the selected target variable is used for forecasting.
""")

st.caption("""
Note: Forecasting models work best with regularly spaced observations.
The application does not currently automatically fill missing dates
or resample irregular time series.
""")

# MODELS
st.header("Forecasting Models")

st.subheader("Econometric Models")

st.markdown("""
- **Holt-Winters:** Uses level, trend, and seasonality to forecast
  future values. Works well with datasets that have relatively
  consistent trends and repeating seasonal patterns. This
  implementation uses additive trend and additive seasonality.

- **ARIMA (AutoRegressive Integrated Moving Average):** Models
  relationships between observations over time using past values,
  differencing, and past forecast errors. Works well with
  non-seasonal time series that have autocorrelation and can be
  made stationary through differencing.

- **SARIMA (Seasonal ARIMA):** Extends ARIMA by incorporating
  seasonal patterns. Works well with datasets that have recurring
  seasonal behavior, such as monthly sales or quarterly economic
  data, especially when seasonality is consistent over time.
""")

st.subheader("Machine Learning Models")

st.markdown("""
- **Random Forest:** Uses an ensemble of decision trees to identify
  relationships between historical observations and future values.
  Works well with nonlinear patterns and complex relationships.
  It is relatively robust to outliers and does not require the
  series to be stationary.

- **Gradient Boosting:** Builds an ensemble of decision trees
  sequentially, with each tree attempting to correct errors made
  by previous trees. Works well with complex, nonlinear
  relationships and patterns that simpler models may not capture.
""")

st.markdown("""
**How the machine learning models work:**

Random Forest and Gradient Boosting use features created from
historical observations rather than receiving the time series
directly. These include:

- Lagged values (1, 2, 3, 6, and 12 periods).
- Rolling averages over the previous 3 and 12 periods.

The models use these features to predict the next observation.
Predictions are then added to the historical data and used to
generate subsequent forecasts. This is called recursive forecasting.
""")

# TRAIN TEST
st.header("Training and Testing")

st.markdown("""
The application uses a chronological holdout split to evaluate
forecasting performance.

The selected forecast horizon determines the number of observations
reserved for testing.

For example, with a forecast horizon of 12:

- **Training set:** All observations except the final 12.
- **Testing set:** The final 12 observations.

Each model is trained using the training data and generates
predictions for the testing period. These predictions are then
compared against the actual test observations.

A chronological split preserves the order of the time series and
ensures that models are evaluated on observations that occur after
their training data.
""")

# METRICS
st.header("Evaluation Metrics")

st.markdown("""
The application uses three metrics to compare forecasting accuracy.
For all three metrics, lower values indicate better performance.

- **RMSE (Root Mean Squared Error):** Measures the typical size
  of forecast errors while penalizing larger errors more heavily.

- **MAE (Mean Absolute Error):** Measures the average absolute
  difference between actual and predicted values.

- **MAPE (Mean Absolute Percentage Error):** Measures the average
  absolute percentage difference between actual and predicted
  values.
  
The comparison table ranks models by RMSE. The model with the
lowest RMSE is highlighted as the best-performing model.
""")

# PLOTS
st.header("Understanding the Forecast Plots")

st.markdown("""
Each model produces an actual-versus-forecast plot containing
three lines:

- **Training Data:** Historical observations used to train the model.
- **Actual:** The real observations in the testing period.
- **Forecast:** The model's predictions for the testing period.

The closer the forecast line follows the actual line, the more
accurate the model's predictions are.

Comparing the plots can also help identify whether a model
captures trends, seasonal patterns, and changes in the data.
""")

st.caption("""
Forecasting Magic is an educational forecasting application.
Model performance depends on the characteristics of the dataset,
the selected forecast horizon, and the model configuration.
""")

