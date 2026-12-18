from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

PLOT_FILE=Path(__file__).resolve().parents[1]/'static'/'anomalies.png'

def prepare(df):
    work=df.copy()
    for col in ['Rating','Rating Count','Minimum Installs']:
        work[col]=pd.to_numeric(work[col],errors='coerce')
    work=work.dropna(subset=['Rating','Rating Count','Minimum Installs']).copy()
    work=work[(work['Rating']>0)&(work['Rating']<=5)]
    work['log_rating_count']=np.log1p(work['Rating Count'].clip(lower=0))
    work['log_installs']=np.log1p(work['Minimum Installs'].clip(lower=0))
    return work

def find_anomalies(df,limit=10):
    work=prepare(df)
    if len(work)<10:return []
    # Обучаем модель на репрезентативной выборке, а не на миллионах строк.
    if len(work)>10000:
        work=work.sample(10000, random_state=42).copy()
    features=['Rating','log_rating_count','log_installs']
    model=IsolationForest(n_estimators=100,max_samples=min(256,len(work)),contamination=0.01,random_state=42)
    model.fit(work[features]); work['anomaly_score']=-model.score_samples(work[features])
    top=work.nlargest(limit,'anomaly_score')
    return top[['App Name','Category','Rating','Rating Count','Minimum Installs','anomaly_score']].fillna('').round(3).to_dict('records')

def make_plot(df,anomalies):
    work=prepare(df)
    if len(work)<10:return None
    # Для графика берём небольшую выборку, чтобы он оставался читаемым.
    if len(work)>2500:work=work.sample(2500,random_state=42)
    features=['Rating','log_rating_count','log_installs']
    model=IsolationForest(n_estimators=100,max_samples=min(256,len(work)),contamination=0.01,random_state=42)
    model.fit(work[features]); work['label']=model.predict(work[features])
    plt.figure(figsize=(7,4))
    normal=work[work.label==1]; unusual=work[work.label==-1]
    plt.scatter(normal['Rating Count'],normal['Minimum Installs'],s=12,alpha=.45,label='Обычные приложения')
    plt.scatter(unusual['Rating Count'],unusual['Minimum Installs'],s=28,marker='x',label='Возможные аномалии')
    plt.xlabel('Количество отзывов');plt.ylabel('Минимальное число установок')
    plt.title('Поиск необычных приложений');plt.legend();plt.tight_layout()
    plt.savefig(PLOT_FILE,dpi=130);plt.close()
    return 'anomalies.png'
