from collections import defaultdict
import hashlib


def jaccard(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def _signature(items, num_perm=64):
    result=[]
    for i in range(num_perm):
        result.append(min(int.from_bytes(hashlib.blake2b(f'{i}:{item}'.encode('utf-8'),digest_size=8).digest(),'big') for item in items))
    return tuple(result)


def find_similar(developer, developers, limit=5, max_profiles=1000):
    if len(developers) > max_profiles:
        chosen=developers.nlargest(max_profiles,'app_count').copy()
        if developer not in set(chosen['developer'].astype(str)):
            current=developers[developers['developer'].astype(str)==str(developer)]
            chosen=__import__('pandas').concat([chosen,current]).drop_duplicates('developer')
        developers=chosen
    profiles={str(row.developer):set(str(row.categories).split(', ')) for row in developers.itertuples()}
    profiles={k:v for k,v in profiles.items() if v and '' not in v}
    if developer not in profiles:return []
    signatures={k:_signature(sorted(v)) for k,v in profiles.items()}
    width=4; index=defaultdict(set)
    for name,sig in signatures.items():
        for band,start in enumerate(range(0,len(sig),width)):
            index[(band,sig[start:start+width])].add(name)
    candidates=set()
    sig=signatures[developer]
    for band,start in enumerate(range(0,len(sig),width)):
        candidates.update(index[(band,sig[start:start+width])])
    candidates.discard(developer)
    # LSH may return no candidates for very small category sets; exact fallback keeps the page useful.
    if not candidates:
        candidates=set(profiles)-{developer}
    result=[(name,jaccard(profiles[developer],profiles[name])) for name in candidates]
    result.sort(key=lambda x:x[1],reverse=True)
    return [{'developer':name,'similarity':round(score,3)} for name,score in result[:limit]]
