from flask import Flask, render_template, request, redirect, url_for, flash
from pathlib import Path
import pickle
import pandas as pd
from services.data_service import load_data, get_developers, get_stats, DATA_PATH
from algorithms.minhash_lsh import find_similar
from algorithms.experiments import run_all_experiments

app = Flask(__name__)
app.secret_key = 'market-analysis-local-session'
df, demo_mode = load_data()
developers = get_developers(df)
_SIMILAR_CACHE = {}


def safe_number(value, default=0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@app.context_processor
def common():
    return {'demo_mode': demo_mode}


@app.route('/')
def index():
    return render_template('index.html', stats=get_stats(df, developers))


@app.route('/developers')
def developer_list():
    q = request.args.get('q', '').strip().lower()
    category = request.args.get('category', '')
    minimum = safe_number(request.args.get('minimum', 0))
    sort = request.args.get('sort', 'rating')
    rows = developers.copy()
    if q:
        rows = rows[rows['developer'].str.lower().str.contains(q, na=False, regex=False)]
    if category:
        rows = rows[rows['categories'].str.contains(category, regex=False, na=False)]
    rows = rows[rows['average_rating'].fillna(0) >= minimum]
    sort_columns = {
        'rating': ['average_rating', 'app_count'],
        'apps': ['app_count', 'average_rating'],
        'reviews': ['reviews', 'average_rating'],
        'installs': ['installs', 'average_rating'],
        'name': ['developer']
    }
    rows = rows.sort_values(sort_columns.get(sort, sort_columns['rating']), ascending=(sort == 'name'), na_position='last')
    total = len(rows)
    return render_template(
        'developers.html', rows=rows.head(300).to_dict('records'), total=total,
        categories=sorted(x for x in df['Category'].dropna().astype(str).unique() if x),
        q=q, category=category, minimum=minimum, sort=sort
    )


@app.route('/apps')
def app_list():
    q = request.args.get('q', '').strip().lower()
    category = request.args.get('category', '')
    minimum = safe_number(request.args.get('minimum', 0))
    sort = request.args.get('sort', 'installs')
    columns = ['App Name', 'App Id', 'Category', 'Rating', 'Rating Count', 'Minimum Installs', 'Developer Id']
    rows = df[columns]
    if q:
        rows = rows[rows['App Name'].fillna('').astype(str).str.lower().str.contains(q, regex=False)]
    if category:
        rows = rows[rows['Category'].astype(str) == category]
    rows = rows[rows['Rating'].fillna(0) >= minimum]
    sort_columns = {'installs': 'Minimum Installs', 'rating': 'Rating', 'reviews': 'Rating Count', 'name': 'App Name'}
    rows = rows.sort_values(sort_columns.get(sort, 'Minimum Installs'), ascending=(sort == 'name'), na_position='last')
    total = len(rows)
    result = rows.head(300).fillna('').to_dict('records')
    return render_template('apps.html', rows=result, total=total,
        categories=sorted(x for x in df['Category'].dropna().astype(str).unique() if x),
        q=q, category=category, minimum=minimum, sort=sort)


@app.route('/analytics')
def analytics():
    category_stats = (df[df['Category'].astype(str).ne('')]
        .groupby('Category', as_index=False)
        .agg(apps=('App Id', 'count'), average_rating=('Rating', 'mean'), reviews=('Rating Count', 'sum'), installs=('Minimum Installs', 'sum'))
        .sort_values('apps', ascending=False).head(12))
    category_rows = category_stats.fillna(0).to_dict('records')
    max_apps = max([row['apps'] for row in category_rows], default=1) or 1
    for row in category_rows:
        row['share'] = round(row['apps'] / max_apps * 100, 1)
    numeric = df[['Rating', 'Rating Count', 'Minimum Installs']].apply(lambda col: pd.to_numeric(col, errors='coerce'))
    corr_reviews_installs = numeric['Rating Count'].corr(numeric['Minimum Installs'])
    corr_rating_reviews = numeric['Rating'].corr(numeric['Rating Count'])
    top_apps = df.nlargest(10, 'Minimum Installs')[['App Name', 'Category', 'Rating', 'Minimum Installs', 'Developer Id']].fillna('').to_dict('records')
    top_developers = developers.nlargest(10, 'installs').fillna(0).to_dict('records')
    return render_template('analytics.html', category_rows=category_rows,
        corr_reviews_installs=None if pd.isna(corr_reviews_installs) else round(float(corr_reviews_installs), 3),
        corr_rating_reviews=None if pd.isna(corr_rating_reviews) else round(float(corr_rating_reviews), 3),
        top_apps=top_apps, top_developers=top_developers)


@app.route('/developer/<path:developer_id>')
def developer_detail(developer_id):
    selected = developers[developers['developer'] == developer_id]
    if selected.empty:
        return render_template('not_found.html'), 404
    info = selected.iloc[0].to_dict()
    if developer_id not in _SIMILAR_CACHE:
        _SIMILAR_CACHE[developer_id] = find_similar(developer_id, developers, limit=5)
    similar = _SIMILAR_CACHE[developer_id]
    apps = df[df['Developer Id'].astype(str) == developer_id][['App Name','Category','Rating','Rating Count','Minimum Installs']].head(50).fillna('').to_dict('records')
    return render_template('developer_detail.html', info=info, similar=similar, apps=apps)


@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    result = []
    selected = {'category': '', 'rating': 4.0, 'installs': 1000}
    if request.method == 'POST':
        selected['category'] = request.form.get('category', '')
        selected['rating'] = safe_number(request.form.get('rating', 0))
        selected['installs'] = safe_number(request.form.get('installs', 0))
        subset = df
        if selected['category']:
            subset = subset[subset['Category'].astype(str) == selected['category']]
        subset = subset[(subset['Rating'].fillna(0) >= selected['rating']) & (subset['Minimum Installs'].fillna(0) >= selected['installs'])]
        ids = set(subset['Developer Id'].dropna().astype(str))
        result = developers[developers['developer'].isin(ids)].sort_values('average_rating', ascending=False).head(30).to_dict('records')
    return render_template('recommend.html', categories=sorted(df['Category'].dropna().astype(str).unique()), result=result, selected=selected, searched=request.method == 'POST')


@app.route('/compare', methods=['GET', 'POST'])
def compare():
    selected_values = {field: '' for field in ('developer1', 'developer2', 'developer3')}
    selected_ids = []
    result = []
    if request.method == 'POST':
        for field in selected_values:
            value = request.form.get(field, '').strip()
            selected_values[field] = value
            if value and value not in selected_ids:
                selected_ids.append(value)
        result = developers[developers['developer'].isin(selected_ids)].copy()
        result['_selection_order'] = result['developer'].map({name: i for i, name in enumerate(selected_ids)})
        result = result.sort_values('_selection_order').drop(columns='_selection_order').to_dict('records')
    options = developers.sort_values('app_count', ascending=False).head(500)['developer'].tolist()
    return render_template('compare.html', options=options, result=result, selected_values=selected_values)


EXPERIMENT_CACHE = Path(__file__).resolve().parent / 'data' / 'experiments_cache.pkl'

def dataset_signature():
    if DATA_PATH.exists():
        stat = DATA_PATH.stat()
        return (str(DATA_PATH.resolve()), stat.st_size, stat.st_mtime_ns)
    return ('demo-data', len(df))

def read_experiment_cache():
    try:
        with EXPERIMENT_CACHE.open('rb') as file:
            cached = pickle.load(file)
        if cached.get('signature') == dataset_signature():
            return cached.get('result')
    except (OSError, EOFError, pickle.PickleError, AttributeError, ValueError):
        pass
    return None

@app.route('/algorithms', methods=['GET'])
def algorithms():
    result = read_experiment_cache()
    return render_template('algorithms.html', result=result, has_results=result is not None)

@app.route('/algorithms/run', methods=['POST'])
def run_algorithms():
    result = run_all_experiments(df, developers)
    payload = {'signature': dataset_signature(), 'result': result}
    try:
        EXPERIMENT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        temporary = EXPERIMENT_CACHE.with_suffix('.tmp')
        with temporary.open('wb') as file:
            pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
        temporary.replace(EXPERIMENT_CACHE)
    except OSError:
        pass
    return render_template('algorithms.html', result=result, has_results=True)

@app.errorhandler(404)
def not_found(error):
    return render_template('not_found.html'), 404


if __name__ == '__main__':
    app.run(debug=False, threaded=True)
