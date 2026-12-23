"""After the fact: does the score of dot_mdi.py prefer the measured signs? Its thread and neighbour parts, true signs against one polarity -> data/dot_mdi/why.csv."""
import sys;from pathlib import Path;sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np,pandas as pd,dot_mdi as X,polarity_test as PT,polarity_mc as M
from multiprocessing import get_context
def f(n):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        PT.PR={(n,'p'):X.problem(n)};p=PT.PR[n,'p'];o=[]
        for s in('true signs','one polarity'):
            r=PT.fixed((n,'p',s));v=p.true if s=='true signs' else np.ones(p.n);o+=[r['logp'],0.5*v@p.K@v]
        return [n,p.n,(p.net>np.median(p.net)*0.2).mean()]+o
if __name__=='__main__':
    T=pd.read_csv(X.OUT/'chains.csv');T=T[T.variant=='frozen']
    N=sorted(T.name.unique())
    with get_context('spawn').Pool(4) as p:
        A=p.map(f,N,chunksize=1);pd.DataFrame([[r[0],r[1],r[3]-r[4],r[5]-r[6],r[4],r[6]] for r in A],columns=['name','patches','threads_true','threads_one','neighbours_true','neighbours_one']).round(1).to_csv(X.OUT/'why.csv',index=False)
