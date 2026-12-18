import numpy as np
import pandas as pd


def find_thresholds(df):
    ratings = pd.to_numeric(df.get('Rating', pd.Series(dtype=float)), errors='coerce').dropna().to_numpy()
    ratings = ratings[(ratings > 0) & (ratings <= 5)]
    scaled = (ratings * 10).astype(int)
    k = min(100000, len(scaled))

    if len(scaled):
        left, right = 10, 50
        for _ in range(6):
            mid = (left + right + 1) // 2
            if np.count_nonzero(scaled >= mid) >= k:
                left = mid
            else:
                right = mid - 1
        rating_answer = left / 10
    else:
        rating_answer = 0

    size_answer = None
    if 'Size' in df.columns:
        raw = df['Size'].dropna().astype(str).str.strip().str.upper()
        number = pd.to_numeric(raw.str.replace(r'[^0-9.]', '', regex=True), errors='coerce')
        is_mb = raw.str.endswith('M')
        sizes = (number.where(~is_mb, number * 1024)).dropna().astype(int).to_numpy()
        sizes = np.sort(sizes[sizes > 0])
        if len(sizes):
            target_index = int(np.ceil(0.9 * len(sizes))) - 1
            left, right = 0, len(sizes) - 1
            while left < right:
                mid = (left + right) // 2
                if mid >= target_index:
                    right = mid
                else:
                    left = mid + 1
            size_answer = int(sizes[left])

    return {'rating': rating_answer, 'size_kb': size_answer, 'count': k, 'valid_ratings': len(scaled)}
