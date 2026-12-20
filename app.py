from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from preprocessing import clean_data, categories, engineer

ROOT = Path(__file__).parent
st.set_page_config(page_title='Цена автомобиля', layout='wide')
with open(ROOT / 'model.pickle', 'rb') as f:
    bundle = pickle.load(f)
model = bundle['model']
sample = pd.read_csv(ROOT / 'example.csv')
metrics = pd.read_csv(ROOT / 'metrics.csv', index_col=0).loc[bundle['name']]
eda = pd.read_csv(ROOT / 'eda.csv')

def predict(df):
    absent = sample.columns.difference(df.columns)
    if len(absent):
        raise ValueError('Не хватает полей — ' + ', '.join(absent))
    if df.empty:
        raise ValueError('Добавьте хотя бы одну машину.')
    x = df[sample.columns].copy()
    for col in ['year', 'km_driven', 'seats']:
        x[col] = pd.to_numeric(x[col], errors='raise')
        if (x[col].dropna() < 0).any() or np.isinf(x[col]).any():
            raise ValueError(f'Проверьте {col}')
    if x.year.isna().any() or x['name'].fillna('').astype(str).str.strip().eq('').any() or not x.year.between(eda.year.min(), 2020).all():
        raise ValueError(f'Укажите название и год от {eda.year.min()} до 2020.')
    x = categories(clean_data(x))
    if bundle['name'] != 'Ridge':
        x = engineer(x, bundle['name'] == 'Ridge full')
    return model.predict(x).round().astype(int)

st.caption('ML AI26   /   РЕГРЕССИЯ   /   ' + bundle['name'])
st.title('Сколько стоит автомобиль?')
st.write('Оценка в единицах исходных объявлений. Данные охватывают машины до 2020 года.')
a, b, d = st.columns(3)
a.metric('Обучающих примеров', f'{len(eda):,}'.replace(',', ' '))
b.metric('R² на тесте', f"{metrics['R2 test']:.3f}")
d.metric('Попадание в ±10%', f"{metrics.hit10:.1%}")
price, explore, weights = st.tabs(['Оценка цены', 'Данные', 'Коэффициенты'])
with price:
    mode = st.radio('Источник', ['Одна машина', 'Загрузить CSV'], horizontal=True)
    if mode == 'Одна машина':
        row = sample.iloc[0].to_dict()
        labels = ['Марка и модель', 'Год выпуска', 'Пробег, км', 'Топливо', 'Продавец',
                  'Коробка передач', 'Владелец', 'Экономичность, км/л или км/кг',
                  'Объём, см³', 'Мощность, bhp', 'Момент и обороты', 'Мест']
        with st.form('car'):
            cols = st.columns(3)
            for i, key in enumerate(row):
                with cols[i % 3]:
                    row[key] = st.text_input(labels[i], str(row[key]))
            submitted = st.form_submit_button('Рассчитать цену', type='primary')
        if submitted:
            try:
                value = predict(pd.DataFrame([row]).replace(r'^\s*$', np.nan))[0]
                if value > 0:
                    st.metric('Прогноз цены', f'{value:,}'.replace(',', ' '))
                else:
                    st.warning('Модель дала неположительную цену. Проверьте характеристики.')
            except ValueError as e:
                st.error(f'Проверьте ввод. {e}')
        st.caption('Категории вводите на английском, как в примере. Неизвестные категории кодируются как базовые. Пропущенные характеристики заполняются по train.')
    else:
        st.download_button('Скачать пример CSV', (ROOT/'example.csv').read_bytes(), 'example.csv')
        file = st.file_uploader('CSV в UTF-8 с разделителем запятой', type='csv')
        if file:
            try:
                data = pd.read_csv(file)
                data['prediction'] = predict(data)
                if (data.prediction <= 0).any():
                    st.warning('Неположительные прогнозы ненадёжны.')
                st.dataframe(data)
                st.download_button('Скачать прогнозы', data[['prediction']].to_csv(index=False), 'prices.csv')
            except (ValueError, UnicodeError) as e:
                st.error(f'Проверьте CSV. {e}')
with explore:
    left, right = st.columns(2)
    left.subheader('Медианная цена по годам')
    left.line_chart(eda.groupby('year').selling_price.median(), color='#007d72')
    right.subheader('Распределение цен')
    counts, edges = np.histogram(eda.selling_price, bins=40)
    right.bar_chart(pd.Series(counts, index=edges[:-1], name='Объявления'), color='#4561b5')
    st.caption('Столбцы показывают число машин в интервале цены. По горизонтали указана левая граница.')
    st.subheader('Мощность и цена')
    st.scatter_chart(eda, x='max_power', y='selling_price', color='#007d72')
with weights:
    w = pd.Series(model[-1].coef_, index=model[0].get_feature_names_out(), name='Вес')
    st.subheader('Коэффициенты Ridge')
    n = st.slider('Сколько показать по модулю', 5, len(w), 12)
    st.bar_chart(w.loc[w.abs().nlargest(n).index], horizontal=True, color='#007d72')
    st.caption('Числовые признаки стандартизованы. Категории сравниваются с базовым уровнем. При взаимодействиях один вес не описывает полный эффект признака.')
    st.dataframe(w.sort_values(key=abs, ascending=False))
