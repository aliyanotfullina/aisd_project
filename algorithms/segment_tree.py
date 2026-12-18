class SegmentTree:
    def __init__(self, values):
        self.n=len(values); self.a=list(values); self.tree=[0]*max(1,4*self.n)
        if self.n: self._build(1,0,self.n-1)
    def _build(self,v,left,right):
        if left==right: self.tree[v]=self.a[left]; return
        mid=(left+right)//2; self._build(2*v,left,mid); self._build(2*v+1,mid+1,right)
        self.tree[v]=self.tree[2*v]+self.tree[2*v+1]
    def query(self,l,r):
        if not self.n:return 0
        return self._query(1,0,self.n-1,l,r)
    def _query(self,v,tl,tr,l,r):
        if tr<l or r<tl:return 0
        if l<=tl and tr<=r:return self.tree[v]
        mid=(tl+tr)//2
        return self._query(2*v,tl,mid,l,r)+self._query(2*v+1,mid+1,tr,l,r)
    def update(self,pos,value):
        self.a[pos]=value; self._update(1,0,self.n-1,pos,value)
    def _update(self,v,tl,tr,pos,value):
        if tl==tr:self.tree[v]=value;return
        mid=(tl+tr)//2
        if pos<=mid:self._update(2*v,tl,mid,pos,value)
        else:self._update(2*v+1,mid+1,tr,pos,value)
        self.tree[v]=self.tree[2*v]+self.tree[2*v+1]
