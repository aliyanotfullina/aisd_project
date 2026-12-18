from pathlib import Path
import pickle
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / 'data' / 'Google-Playstore.csv'
CACHE_DIR = Path(__file__).resolve().parents[1] / 'data' / '.cache'

def _signature():
    if DATA_PATH.exists():
        st = DATA_PATH.stat()
        return (st.st_size, st.st_mtime_ns)
    return ('demo', 1)

def _cache_read(name):
    try:
        with (CACHE_DIR / name).open('rb') as f:
            payload = pickle.load(f)
        if payload.get('signature') == _signature():
            return payload.get('value')
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError):
        return None
    return None

def _cache_write(name, value):
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        target = CACHE_DIR / name
        temp = target.with_suffix('.tmp')
        with temp.open('wb') as f:
            pickle.dump({'signature': _signature(), 'value': value}, f, protocol=pickle.HIGHEST_PROTOCOL)
        temp.replace(target)
    except OSError:
        pass


def demo_data():
    rows = [
        ('Заметки дня','demo.notes','Productivity',4.5,1200,50000,'Разработка Север','2021-05-01'),
        ('Планировщик','demo.plan','Productivity',4.2,800,20000,'Разработка Север','2021-06-10'),
        ('Фото редактор','demo.photo','Photography',4.7,9000,500000,'Студия Фиолет','2021-04-15'),
        ('Камера плюс','demo.camera','Photography',4.1,500,10000,'Студия Фиолет','2021-03-20'),
        ('Изучаем слова','demo.words','Education',4.8,4000,100000,'Учебные приложения','2021-06-01'),
        ('Математика','demo.math','Education',4.6,2000,80000,'Учебные приложения','2021-02-01'),
        ('Погода','demo.weather','Weather',3.9,100,1000,'Маленькая команда','2021-01-01'),
    ]
    return pd.DataFrame(rows, columns=['App Name','App Id','Category','Rating','Rating Count','Minimum Installs','Developer Id','Last Updated'])


def load_data():
    cached = _cache_read('data.pkl')
    if cached is not None:
        return cached, not DATA_PATH.exists()
    if not DATA_PATH.exists():
        result = demo_data()
        _cache_write('data.pkl', result)
        return result, True
    use = ['App Name','App Id','Category','Rating','Rating Count','Minimum Installs','Developer Id','Last Updated','Free','Size']
    df = pd.read_csv(DATA_PATH, usecols=lambda c: c in use, low_memory=False)
    for col in ['Rating','Rating Count','Minimum Installs']:
        if col not in df:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors='coerce')
    for col in ['App Name','App Id','Category','Developer Id','Last Updated']:
        if col not in df:
            df[col] = ''
    df['Developer Id'] = df['Developer Id'].fillna('').astype(str)
    df = df[df['Developer Id'].str.strip() != ''].copy()
    df['Rating Count'] = df['Rating Count'].fillna(0)
    df['Minimum Installs'] = df['Minimum Installs'].fillna(0)
    df['Category'] = df['Category'].fillna('')
    _cache_write('data.pkl', df)
    return df, False


def get_developers(df):
    cached = _cache_read('developers.pkl')
    if cached is not None:
        return cached
    stats = df.groupby('Developer Id', as_index=False).agg(
        app_count=('App Id', 'count'),
        average_rating=('Rating', 'mean'),
        reviews=('Rating Count', 'sum'),
        installs=('Minimum Installs', 'sum')
    )
    category_data = (
        df.loc[df['Category'].notna() & df['Category'].astype(str).ne(''), ['Developer Id', 'Category']]
        .drop_duplicates()
        .groupby('Developer Id', as_index=False)['Category']
        .agg(', '.join)
    )
    data = stats.merge(category_data, on='Developer Id', how='left')
    data = data.rename(columns={'Developer Id': 'developer', 'Category': 'categories'})
    data['categories'] = data['categories'].fillna('')
    data = data.sort_values(['average_rating','app_count'], ascending=False, na_position='last').reset_index(drop=True)
    _cache_write('developers.pkl', data)
    return data


def get_apps(df):
    return df


def get_stats(df, developers):
    return {
        'apps': len(df),
        'developers': len(developers),
        'categories': int(df['Category'].nunique()),
        'reviews': int(df['Rating Count'].sum())
    }
