import numpy as np
import pandas as pd

import re

def parse_torque(value):
    text = str(value).lower().replace(',', '')
    numbers = re.findall(r'\d+(?:\.\d+)?', text)
    if not numbers:
        return np.nan, np.nan
    torque = float(numbers[0])
    if 'kgm' in text and 'nm' not in text:
        torque *= 9.80665
    rpm = float(numbers[-1]) if len(numbers) > 1 else np.nan
    return torque, rpm

def clean_data(df):
    df = df.copy()
    for col in ['mileage', 'engine', 'max_power']:
        df[col] = df[col].astype(str).str.extract(r'(\d+(?:\.\d+)?)', expand=False).astype(float)
    df[['torque', 'max_torque_rpm']] = df['torque'].apply(parse_torque).tolist()
    return df

def categories(df):
    x = df.drop(columns='selling_price', errors='ignore').copy()
    x['name'] = x['name'].str.split().str[0]
    return x

def engineer(x, interaction=True):
    x = x.copy()
    age = 2020 - x['year']
    x['age_squared'] = age ** 2
    x['log_km'] = np.log1p(x['km_driven'])
    if interaction:
        x['power_age'] = x['max_power'] * age
        x['power_squared'] = x['max_power'] ** 2
    return x
