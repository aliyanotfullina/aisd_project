from __future__ import annotations
import math, random, time
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from .hashmap import MyHashMap
from .segment_tree import SegmentTree


def _timed(fn):
    t=time.perf_counter(); value=fn(); return value, (time.perf_counter()-t)*1000


def _size_kb(value):
    if pd.isna(value): return np.nan
    s=str(value).strip().replace(',', '')
    try:
        if s.lower().endswith('mb'): return float(s[:-2])*1024
        if s.lower().endswith('gb'): return float(s[:-2])*1024*1024
        if s.lower().endswith('kb'): return float(s[:-2])
        if s.endswith('M'): return float(s[:-1])*1024
        if s.endswith('k'): return float(s[:-1])
        if s.lower() in ('varies with device','nan',''): return np.nan
        return float(s)
    except (TypeError,ValueError): return np.nan


def _hashmap(df):
    keys=df['App Id'].dropna().head(60000).astype(str).drop_duplicates().head(30000).tolist()
    if not keys: return {'title':'HashMap','description':'Индекс App Id → row_id с цепочками коллизий.','metrics':[],'note':'Нет App Id для индекса.'}
    sample=keys
    def build():
        h=MyHashMap(capacity=8)
        for i,k in enumerate(sample): h.put(k,i)
        return h
    h,build_ms=_timed(build)
    targets=[sample[i] for i in np.linspace(0,len(sample)-1,min(30,len(sample)),dtype=int)]
    def linear():
        for k in targets:
            try: sample.index(k)
            except ValueError: pass
    def hashed():
        for k in targets: h.get(k)
    _,linear_ms=_timed(linear); _,hash_ms=_timed(hashed)
    chains=[len(b) for b in h.buckets]
    return {'title':'HashMap','description':'Собственная хеш-таблица с методом цепочек; ключ — App Id, значение — позиция в тестовой выборке.','metrics':[('Размер выборки',f'{len(keys):,}'.replace(',',' ')),('Построение',f'{build_ms:.2f} мс'),('Линейный поиск, 30 запросов',f'{linear_ms:.2f} мс'),('HashMap, 30 запросов',f'{hash_ms:.2f} мс'),('Ёмкость',f'{h.capacity:,}'.replace(',',' ')),('Коэффициент заполнения',f'{h.load_factor():.3f}'),('Пустых корзин',f'{sum(x==0 for x in chains):,}'.replace(',',' ')),('Максимальная длина цепочки',str(max(chains,default=0)))],'note':'Эксперимент ограничен первыми 30 000 уникальными App Id, чтобы не замедлять сайт. При добавлении элемента коэффициент заполнения выше 0,75 вызывает удвоение таблицы.'}


def _segment(df):
    values=pd.to_numeric(df['Rating Count'],errors='coerce').fillna(0).clip(lower=0).astype('int64').head(20000).tolist()
    if not values: return {'title':'Segment Tree','description':'Сумма на отрезке и точечное обновление.','metrics':[],'note':'Нет числовых данных.'}
    tree,build_ms=_timed(lambda:SegmentTree(values))
    rng=random.Random(42); ops=[]
    for _ in range(1000):
        if rng.random()<.5: ops.append(('u',rng.randrange(len(values)),rng.randrange(1000000)))
        else:
            l=rng.randrange(len(values)); ops.append(('q',l,rng.randrange(l,len(values))))
    def tree_ops():
        for op in ops:
            if op[0]=='u': tree.update(op[1],op[2])
            else: tree.query(op[1],op[2])
    # The reference implementation is intentionally a simple list scan/update.
    def naive_ops():
        arr=values.copy()
        for op in ops:
            if op[0]=='u': arr[op[1]]=op[2]
            else: sum(arr[op[1]:op[2]+1])
    _,tree_ms=_timed(tree_ops); _,naive_ms=_timed(naive_ops)
    qs=sum(o[0]=='q' for o in ops); us=len(ops)-qs
    return {'title':'Segment Tree','description':'Дерево отрезков поддерживает SUM [l..r] и SET i x. В сравнении используются одинаковые 1 000 смешанных операций.','metrics':[('Элементов',f'{len(values):,}'.replace(',',' ')),('Построение дерева',f'{build_ms:.2f} мс'),('Операций', '1 000'),('Запросов суммы',str(qs)),('Обновлений',str(us)),('Segment Tree',f'{tree_ms:.2f} мс'),('Наивный проход',f'{naive_ms:.2f} мс'),('Отношение времени',f'{naive_ms/tree_ms:.2f}×' if tree_ms else '—')],'note':'Сложность: построение O(n), запрос и обновление O(log n). Наивная сумма — O(n), обновление — O(1). Время зависит от длины выбранного диапазона.'}


def _bootstrap(df):
    rated=df.dropna(subset=['App Id','Rating']).copy(); rated=rated[pd.to_numeric(rated.Rating,errors='coerce').between(1,5)].drop_duplicates('App Id')
    if len(rated)>10000: rated=rated.sample(n=10000,random_state=42)
    x=rated.Rating.to_numpy(float)
    if not len(x): return {'title':'Bootstrap','description':'Оценка среднего и 95%-го доверительного интервала.','metrics':[],'note':'Нет корректных рейтингов 1–5.'}
    def boot(repeats,stat):
        rng=np.random.default_rng(42); out=np.empty(repeats)
        for i in range(repeats): out[i]=stat(rng.choice(x,size=len(x),replace=True))
        return np.percentile(out,[2.5,97.5])
    (ci200, t200)=_timed(lambda:boot(200,np.mean)); (ci1000,t1000)=_timed(lambda:boot(1000,np.mean)); (med,tm)=_timed(lambda:boot(1000,np.median))
    return {'title':'Bootstrap','description':'Каждый повтор формирует выборку с возвращением. Интервал — процентили 2,5% и 97,5%. Используется фиксированный seed=42.','metrics':[('Приложений после очистки',f'{len(x):,}'.replace(',',' ')),('Средний рейтинг',f'{np.mean(x):.3f}'),('95% интервал, 200 повторов',f'[{ci200[0]:.3f}; {ci200[1]:.3f}]'),('Время, 200 повторов',f'{t200:.1f} мс'),('95% интервал, 1 000 повторов',f'[{ci1000[0]:.3f}; {ci1000[1]:.3f}]'),('Время, 1 000 повторов',f'{t1000:.1f} мс'),('Медиана; 95% интервал',f'{np.median(x):.3f}; [{med[0]:.3f}; {med[1]:.3f}]'),('Время для медианы',f'{tm:.1f} мс')],'note':'Ограничение: при более чем 10 000 приложений берётся случайная выборка random_state=42. Интервал не устраняет смещение исходных данных, сезонность и зависимость наблюдений.'}


def _binary(df):
    rating=pd.to_numeric(df.Rating,errors='coerce').dropna(); rating=rating[rating.between(1,5)]
    K=100000
    if len(rating)<K: rating_answer='Нет решения: корректных рейтингов меньше K=100 000'
    else:
        vals=np.rint(rating.to_numpy()*10).astype(int); lo,hi=10,50
        while lo<hi:
            mid=(lo+hi+1)//2
            if np.count_nonzero(vals>=mid)>=K: lo=mid
            else: hi=mid-1
        rating_answer=f'{lo/10:.1f}'
    if 'Size' in df and 'Free' in df:
        free_mask=df['Free'].astype(str).str.lower().isin(['true','1','yes'])
        free=df.loc[free_mask,'Size'].map(_size_kb).dropna()
    else:
        free=pd.Series(dtype=float)
    if len(free):
        a=np.floor(free.to_numpy()).astype(int); target=int(0.9*len(a)); lo,hi=0,int(a.max())+1
        while lo<hi:
            mid=(lo+hi)//2
            if np.count_nonzero(a<=mid)>=target: hi=mid
            else: lo=mid+1
        size_answer=f'{lo:,} КБ'.replace(',',' ')
    else: size_answer='Нет данных Free/Size'
    # Benchmark notebook's size threshold on growing prefixes.
    timings=[]
    if len(free):
        arr=np.floor(free.to_numpy()).astype(int)
        for n in sorted(set(k for k in (1000,10000,100000,len(arr)) if k<=len(arr))):
            sub=arr[:n]; t=time.perf_counter(); l,r=0,int(sub.max())+1; target=int(.9*n)
            while l<r:
                m=(l+r)//2
                if np.count_nonzero(sub<=m)>=target:r=m
                else:l=m+1
            timings.append(f'{n:,}: {((time.perf_counter()-t)*1000):.2f} мс'.replace(',',' '))
    return {'title':'Бинарный поиск по ответу','description':'solve_1 ищет максимальный рейтинг, который имеют не менее K=100 000 приложений. solve_2 ищет минимальный размер, которого достаточно для 90% бесплатных приложений.','metrics':[('Порог рейтинга при K=100 000',rating_answer),('Корректных рейтингов',f'{len(rating):,}'.replace(',',' ')),('Порог размера для 90% Free',size_answer),('Бесплатных приложений с известным размером',f'{len(free):,}'.replace(',',' '))],'note':'Время solve_2 на возрастающих выборках: '+('; '.join(timings) if timings else 'недостаточно данных')+'. Размеры K и M переводятся в КБ.'}


def _minhash(developers):
    profiles={str(r.developer):set(str(r.categories).split(', ')) for r in developers.itertuples() if str(r.categories).strip()}
    profiles={k:v for k,v in profiles.items() if len(v)>=2}
    if len(profiles)>500:
        chosen=random.Random(42).sample(sorted(profiles),500); profiles={k:profiles[k] for k in chosen}
    names=sorted(profiles); q=names[:min(10,len(names))]
    if len(names)<2:return {'title':'MinHash + LSH','description':'Профиль разработчика — множество категорий приложений; точная близость — коэффициент Жаккара.','metrics':[],'note':'Недостаточно профилей с двумя и более категориями.'}
    # deterministic MinHash using universal hashes over category ids
    universe={v:i+1 for i,v in enumerate(sorted(set().union(*profiles.values())))}; prime=4294967311; rng=np.random.default_rng(42)
    results=[]
    for nperm in (64,128,256):
        aa=rng.integers(1,prime-1,size=nperm,dtype=np.int64); bb=rng.integers(0,prime-1,size=nperm,dtype=np.int64)
        sig={k:np.array([min((aa*j+bb)%prime) for j in [universe[x] for x in vals]] if vals else np.full(nperm,prime),dtype=np.int64) for k,vals in profiles.items()}
        exact={u:{v for v in names if v!=u and len(profiles[u]&profiles[v])/len(profiles[u]|profiles[v])>=.5} for u in q}
        for width in ((2,4,8,16) if nperm==128 else (4,)):
            if nperm%width:continue
            t=time.perf_counter(); buckets={}
            for name,s in sig.items():
                for band,start in enumerate(range(0,nperm,width)): buckets.setdefault((band,tuple(s[start:start+width])),set()).add(name)
            found={}
            for u in q:
                c=set()
                for band,start in enumerate(range(0,nperm,width)): c.update(buckets.get((band,tuple(sig[u][start:start+width])),set()))
                c.discard(u); found[u]=c
            elapsed=(time.perf_counter()-t)*1000
            total=sum(len(v) for v in exact.values()); hits=sum(len(exact[u]&found[u]) for u in q)
            cand=sum(len(v) for v in found.values())/len(q)
            results.append((nperm,width,cand,(hits/total if total else float('nan')),elapsed))
    metrics=[('Профилей разработчиков',f'{len(profiles):,}'.replace(',',' ')),('Порог точного сходства Жаккара','≥ 0,5'),('Контрольных запросов',str(len(q)))]
    metrics += [(f'{p} хешей; ширина {w}',f'{c:.1f} кандидата/запрос; recall {r:.3f}; {t:.1f} мс') for p,w,c,r,t in results]
    return {'title':'MinHash + LSH','description':'Профиль разработчика — множество категорий. MinHash строит подписи длиной 64/128/256; LSH делит подпись на полосы заданной ширины. Recall измеряется относительно точных пар с Jaccard ≥ 0,5.','metrics':metrics,'note':'Профили ограничены 500 разработчиками с двумя и более категориями; запросы — до 10 профилей. Это ограничение делает повторный запуск эксперимента управляемым. Больше кандидатов обычно повышает полноту, но увеличивает объём проверки.'}


def _isolation(df):
    cols=['Rating','Rating Count','Minimum Installs']; work=df[cols].apply(pd.to_numeric,errors='coerce').dropna(); work=work[(work.Rating.between(1,5))&(work['Rating Count']>=0)&(work['Minimum Installs']>=0)]
    if len(work)>5000:work=work.sample(5000,random_state=42)
    if len(work)<20:return {'title':'Isolation Forest','description':'Выявляет необычные сочетания рейтинга, отзывов и установок.','metrics':[],'note':'Недостаточно корректных наблюдений.'}
    X=np.column_stack([work.Rating.to_numpy(),np.log1p(work['Rating Count']),np.log1p(work['Minimum Installs'])]); ref=None; metrics=[('Объём выборки',f'{len(X):,}'.replace(',',' '))]
    configs=[('деревья',n,256,.01) for n in (25,100,200)]+[('max_samples',100,n,.01) for n in (64,256,512)]+[('contamination',100,256,c) for c in (.01,.05)]
    for kind,trees,samples,cont in configs:
        model=IsolationForest(n_estimators=trees,max_samples=min(samples,len(X)),contamination=cont,random_state=42,n_jobs=1)
        t=time.perf_counter(); model.fit(X); fit=(time.perf_counter()-t)*1000
        t=time.perf_counter(); scores=-model.score_samples(X); score=(time.perf_counter()-t)*1000
        top=set(np.argsort(-scores,kind='stable')[:10].tolist())
        if kind=='деревья' and trees==100:ref=top
        overlap=len(top&ref) if ref is not None else 10
        label=f'{trees} деревьев' if kind=='деревья' else (f'max_samples={samples}' if kind=='max_samples' else f'contamination={cont:.2f}')
        metrics.append((label,f'fit {fit:.1f} мс; score {score:.1f} мс; совпадение top-10: {overlap}/10'))
    base=IsolationForest(n_estimators=100,max_samples=min(256,len(X)),contamination=.01,random_state=42,n_jobs=1).fit(X)
    scores=-base.score_samples(X); idx=np.argsort(-scores,kind='stable')[:10]
    anomalies=[]
    cols_show=[c for c in ['App Name','Category','Rating','Rating Count','Minimum Installs'] if c in df.columns]
    sampled=df.loc[work.index,cols_show].copy(); sampled['anomaly_score']=scores
    for _,r in sampled.iloc[idx].iterrows(): anomalies.append({k:(float(v) if isinstance(v,(np.floating,)) else v) for k,v in r.to_dict().items()})
    return {'title':'Isolation Forest','description':'Признаки: Rating, log1p(Rating Count), log1p(Minimum Installs). Сравниваются число деревьев, размер подвыборки на дерево и contamination.','metrics':metrics,'note':'Модель обучается на случайной выборке до 5 000 строк (seed=42). Совпадение top-10 показывает устойчивость списка аномалий при изменении параметров.','anomalies':anomalies}


def run_all_experiments(df, developers):
    jobs=[lambda:_hashmap(df),lambda:_segment(df),lambda:_binary(df),lambda:_bootstrap(df),lambda:_minhash(developers),lambda:_isolation(df)]
    cards=[]; errors=[]
    for job in jobs:
        try: cards.append(job())
        except Exception as e: errors.append(str(e))
    return {'cards':cards,'errors':errors,'generated_at':datetime.now().strftime('%d.%m.%Y %H:%M:%S'),'row_count':len(df)}
