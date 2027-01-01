import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from feature_engineering import engineer_features
from forecast import forecast_next_30_days
from preprocess import aggregate_daily_sales
from train_model import prepare_data_for_training, train_arima, train_random_forest


def test_days_without_orders_count_as_zero():
    orders = pd.DataFrame({
        'Order Date': pd.to_datetime(['2024-01-01', '2024-01-01', '2024-01-04']),
        'Sales': [10.0, 5.0, 7.0],
    })
    assert aggregate_daily_sales(orders)['sales'].tolist() == [15, 0, 0, 7]


def test_forecast_continues_from_the_last_day():
    # 100 a day at first, 500 a day in the part the models were not trained on
    daily = pd.DataFrame({'date': pd.date_range('2024-01-01', periods=200), 'sales': np.r_[[100.0] * 160, [500.0] * 40]})
    daily['sales'] += np.random.default_rng(0).normal(0, 5, 200)
    forest = train_random_forest(*prepare_data_for_training(engineer_features(daily.copy())))
    arima = train_arima(daily.set_index('date')['sales'].asfreq('D')[:160])

    forecast = forecast_next_30_days(forest, arima, daily)

    assert forecast['Date'].iloc[0] == daily['date'].iloc[-1] + pd.Timedelta(days=1)
    assert len(forecast) == 30
    assert forecast['ARIMA_Forecast'].between(450, 550).all()
