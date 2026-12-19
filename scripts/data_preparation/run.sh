#!/bin/bash
# Core 11 time-series forecasting benchmarks
python scripts/data_preparation/ETTh1/generate_training_data.py
python scripts/data_preparation/ETTh2/generate_training_data.py
python scripts/data_preparation/ETTm1/generate_training_data.py
python scripts/data_preparation/ETTm2/generate_training_data.py
python scripts/data_preparation/Weather/generate_training_data.py
python scripts/data_preparation/ExchangeRate/generate_training_data.py
python scripts/data_preparation/Illness/generate_training_data.py
python scripts/data_preparation/COVID19/generate_training_data.py
python scripts/data_preparation/VIX/generate_training_data.py
python scripts/data_preparation/NABCPU/generate_training_data.py
python scripts/data_preparation/Sunspots/generate_training_data.py
