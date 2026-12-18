class MyHashMap:
    MAX_LOAD_FACTOR = 0.75
    def __init__(self, capacity=8):
        if capacity <= 0: raise ValueError('capacity должна быть положительной')
        self.capacity=capacity; self.size=0; self.buckets=[[] for _ in range(capacity)]
    def _index(self,key): return hash(key)%self.capacity
    def load_factor(self): return self.size/self.capacity
    def _resize(self):
        old=self.buckets; self.capacity*=2; self.buckets=[[] for _ in range(self.capacity)]
        for bucket in old:
            for key,value in bucket: self.buckets[self._index(key)].append((key,value))
    def put(self,key,value):
        bucket=self.buckets[self._index(key)]
        for i,(old_key,_) in enumerate(bucket):
            if old_key==key: bucket[i]=(key,value); return
        if (self.size+1)/self.capacity>self.MAX_LOAD_FACTOR:
            self._resize(); bucket=self.buckets[self._index(key)]
        bucket.append((key,value)); self.size+=1
    def get(self,key):
        for old_key,value in self.buckets[self._index(key)]:
            if old_key==key:return value
        return None
    def remove(self,key):
        bucket=self.buckets[self._index(key)]
        for i,(old_key,_) in enumerate(bucket):
            if old_key==key: del bucket[i]; self.size-=1; return True
        return False

def build_index(df):
    result=MyHashMap()
    for row_id,key in enumerate(df['App Id'].fillna('').astype(str)):
        if key: result.put(key,row_id)
    return result
