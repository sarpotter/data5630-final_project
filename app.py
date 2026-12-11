import streamlit as st
import pandas as pd
import numpy as np
from forecast import prep_data, split_data, run_forecasts, draw_graph
import plotly.graph_objects as go


# THEME COLORS
# #40164d - Dark Purple
# #643A71 - Magenta
# #8B5FBF - Bright purple
# #D183C9 - Light Magenta
# #FEC0CE - Light pink

# Set up web page
st.set_page_config(
    page_title="Forecasting Magic",
    page_icon=":crystal_ball:",
    layout="wide"
)

st.title("Forecasting Magic :crystal_ball:")
st.write("Welcome! Upload your dataset, select your target variable, and watch the magic happen!")
st.write("For more information, open the sidebar and click on the 'About' page.")

# Initialize session state
if "data_previewed" not in st.session_state:
    st.session_state.data_previewed = False

if "df" not in st.session_state:
    st.session_state.df = None

# Markdown/CSS
st.markdown(
    """
    <style>
    .st-key-horizon_container, .st-key-model_container, .st-key-date_filter_container, .st-key-period_container {
        background-color: #40164d;
        border-radius: 10px;
        padding: 16px;
        min-height: 220px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Upload CSV file, or choose from sample data
with st.expander("Choose Your Data", expanded=True):
    data_source = st.segmented_control(
        "Data Source",
        options=["Upload File", "Use Sample Data"],
        default="Upload File",
        label_visibility="collapsed"
    )

    if data_source == "Upload File":

        uploaded_file = st.file_uploader(
            "Choose a CSV file",
            type="csv"
        )

    else:

        sample_data_option = st.selectbox(
            "Select Sample Data",
            ("Airline Passengers", "US Macro Data")
        )

        if sample_data_option == "Airline Passengers":
            uploaded_file = "airline_passengers.csv"
        else:
            uploaded_file = "US_macro_Quarterly.csv"

# Preview Data button
if st.button("Upload Data") and uploaded_file is not None:
    try:
        st.session_state.df = pd.read_csv(uploaded_file)
        st.session_state.data_previewed = True

    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.session_state.data_previewed = False

# Display preview and forecasting controls
if st.session_state.data_previewed:

    df = st.session_state.df

    try:
        # Show data preview
        with st.expander("Data Preview & Info", expanded=True):
            st.caption("Missing values in the selected date and target columns are removed before forecasting.")
            tab1, tab2 = st.tabs(["Preview", "Statistics"])

            with tab1:
                st.subheader("Data Preview:")
                st.dataframe(df.head())

            with tab2:
                st.subheader("Statistics:")
                st.write(df.describe())

        # Select date and target columns
        date_column = st.selectbox("Select your date column", df.columns, index=0)
        target_column = st.selectbox("Select your target variable", df.columns,index=1)

        # Pick forecast horizon, date range, & models
        col1, col2, col3 = st.columns(3)

        with col1:
            with st.container(border=True, key="horizon_container"):
                st.subheader("Select Forecast Horizon")

                forecast_horizon = st.slider(
                    "Select forecast horizon",
                    min_value=1,
                    max_value=100,
                    value=12
                )

        with col2:
            with st.container(border=True, key="date_filter_container"):
                # Date range filtering
                st.subheader("Filter Date Range")

                date_preview = pd.to_datetime(df[date_column], errors="coerce").dropna()

                min_date = date_preview.min().date()
                max_date = date_preview.max().date()

                col2_1, col2_2 = st.columns(2)

                with col2_1:
                    start_date = st.date_input(
                        "Start Date",
                        value=min_date,
                        min_value=min_date,
                        max_value=max_date
                    )

                with col2_2:
                    end_date = st.date_input(
                        "End Date",
                        value=max_date,
                        min_value=min_date,
                        max_value=max_date
                    )

        with col3:
            with st.container(border=True, key="model_container"):
                st.subheader("Select Forecasting Model")
                col31, col32 = st.columns(2)
                with col31:
                    holt_winters = st.checkbox(
                        "Holt-Winters",
                        value=False
                    )
                    arima = st.checkbox(
                        "ARIMA",
                        value=False
                    )
                    sarima = st.checkbox(
                        "SARIMA",
                        value=False
                    )
                with col32:
                    random_forest = st.checkbox(
                        "Random Forest",
                        value=False
                    )

                    gradient_boosting = st.checkbox(
                        "Gradient Boosting",
                        value=False
                    )

                    select_all = st.checkbox(
                        "Run All Models",
                        value=False
                    )

        if select_all:
            holt_winters = True
            arima = True
            sarima = True
            random_forest = True
            gradient_boosting = True

        seasonal_period = 12

        if holt_winters or sarima:
            seasonal_option = st.selectbox(
                "Seasonal Period",
                options=[
                    "Daily (365)",
                    "Weekly (7)",
                    "Monthly (12)",
                    "Quarterly (4)",
                    "Other"
                ],
                index=2
            )

            if seasonal_option == "Other":
                seasonal_period = st.number_input(
                    "Enter seasonal period",
                    min_value=2,
                    max_value=365,
                    value=12,
                    step=1
                )
            else:
                seasonal_period = int(seasonal_option.split("(")[1].split(")")[0])

        # Run Forecasting
        if st.button("Run Forecasting Magic!", key="run_forecasting"):

            try:
                filtered_df = df.copy()

                filtered_df[date_column] = pd.to_datetime(
                    filtered_df[date_column],
                    errors="coerce"
                )

                filtered_df = filtered_df[
                    (filtered_df[date_column].dt.date >= start_date) &
                    (filtered_df[date_column].dt.date <= end_date)
                ]

                verify_target = pd.to_numeric(
                    filtered_df[target_column],
                    errors="coerce"
                )

                if verify_target.notna().sum() == 0:
                    st.error("The selected target variable contains no numeric values after filtering. Please select a different target variable or adjust the date range.")
                    st.stop()

                # Prepare data
                series = prep_data(
                    filtered_df,
                    date_column,
                    target_column
                )

                # Split data
                train, test = split_data(
                    series,
                    forecast_horizon
                )

                # Check selected models
                algos = []

                if holt_winters:
                    algos.append("holt_winters")

                if arima:
                    algos.append("arima")

                if sarima:
                    algos.append("sarima")

                if random_forest:
                    algos.append("random_forest")

                if gradient_boosting:
                    algos.append("gradient_boosting")



                if not algos:
                    st.warning(
                        "Please select at least one forecasting model."
                    )

                else:
                    # Run forecasts
                    results, metrics = run_forecasts(
                        train,
                        test,
                        algos,
                        periods=seasonal_period
                    )

                    # Sort metrics by RMSE
                    metrics.sort_values(
                        by="RMSE",
                        inplace=True
                    )

                    # Highlight best-performing model
                    best_model = metrics.index[0]

                    def highlight_best(row):
                        if row.name == best_model:
                            return [
                                "background-color: #8B5FBF; font-weight: bold"
                            ] * len(row)

                        return [""] * len(row)

                    styled_metrics = metrics.style.apply(
                        highlight_best,
                        axis=1
                    )

                    st.success("Forecasting completed!")

                    # Display metrics
                    st.subheader("Model Performance")
                    st.dataframe(styled_metrics)

                    # Display forecasts
                    st.subheader("Actual vs. Forecast")

                    # If both econometic and machine learning models are selected, display them in separate columns
                    econometrics = ['holt_winters', 'arima', 'sarima']
                    machine_learning = ['random_forest', 'gradient_boosting']

                    # Keep only models that were actually selected and run
                    econometric_results = {
                        name: forecast
                        for name, forecast in results.items()
                        if name in econometrics
                    }

                    ml_results = {
                        name: forecast
                        for name, forecast in results.items()
                        if name in machine_learning
                    }

                    if econometric_results and ml_results:
                        figcol1, figcol2 = st.columns(2)

                        # Display econometric graphs
                        with figcol1:
                            st.markdown("**Econometric Models**")
                            for model_name, forecast in econometric_results.items():
                                fig = draw_graph(train, test, forecast, model_name, target_column)
                                if model_name == best_model:
                                    fig.update_layout(
                                        title=(
                                            f"🏆 {model_name.replace('_', ' ').title()} - Best Model"
                                            if model_name == best_model
                                            else model_name.replace("_", " ").title()
                                        ),
                                        hovermode="x unified",
                                        template="plotly_dark",
                                        paper_bgcolor="#40164d",
                                        plot_bgcolor="#1E1E1E",
                                        margin=dict(l=40, r=20, t=60, b=40)
                                    )
                                st.plotly_chart(fig, use_container_width=True)

                        # Display machine learning graphs
                        with figcol2:
                            st.markdown("**Machine Learning Models**")
                            for model_name, forecast in ml_results.items():
                                fig = draw_graph(train, test, forecast, model_name, target_column)
                                if model_name == best_model:
                                    fig.update_layout(
                                        title=(
                                            f"🏆 {model_name.replace('_', ' ').title()} - Best Model"
                                            if model_name == best_model
                                            else model_name.replace("_", " ").title()
                                        ),
                                        hovermode="x unified",
                                        template="plotly_dark",
                                        paper_bgcolor="#40164d",
                                        plot_bgcolor="#1E1E1E",
                                        margin=dict(l=40, r=20, t=60, b=40)
                                    )
                                st.plotly_chart(fig, use_container_width=True)

                    # Only machine learning or only econometric models selected
                    else:
                        for model_name, forecast in results.items():
                            fig = draw_graph(train, test, forecast, model_name, target_column)
                            if model_name == best_model:
                                    fig.update_layout(
                                        title=(
                                            f"🏆 {model_name.replace('_', ' ').title()} - Best Model"
                                            if model_name == best_model
                                            else model_name.replace("_", " ").title()
                                        ),
                                        hovermode="x unified",
                                        template="plotly_dark",
                                        paper_bgcolor="#40164d",
                                        plot_bgcolor="#1E1E1E",
                                        margin=dict(l=40, r=20, t=60, b=40)
                                    )
                            st.plotly_chart(fig, use_container_width=True)

            except Exception as e:
                st.error(f"Error during forecasting: {e}")

    except Exception as e:
        st.error(f"Error displaying data: {e}")