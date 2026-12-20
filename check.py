from streamlit.testing.v1 import AppTest
from pathlib import Path
import pandas as pd
import numpy as np
from preprocessing import clean_data, categories, engineer
import pickle
root = Path(__file__).parent
with open(root/'model.pickle','rb') as f:
    model = pickle.load(f)['model']
df = pd.read_csv(root/'example.csv')
expected = [352484, 740174, 115858]
assert model.predict(engineer(categories(clean_data(df)))).round().tolist() == expected
at = AppTest.from_file(str(root/'app.py'), default_timeout=30).run()
assert not at.exception
at.button[0].click().run()
assert not at.exception and at.metric[-1].value == '352 484'
at.text_input[0].set_value('')
at.button[0].click().run()
assert at.error
at.radio[0].set_value('Загрузить CSV').run()
assert not at.exception
print('OK', expected)
at.get('file_uploader')[0].upload('example.csv', (root/'example.csv').read_bytes(), 'text/csv').run()
assert not at.exception and at.dataframe[0].value.prediction.tolist() == expected
print('CSV OK')
