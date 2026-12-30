import csv,json,sys,math,collections,statistics
sys.path.insert(0,'.')
from math import gcd
PRIMES=[]
def primes_upto(n):
    sieve=[True]*(n+1); out=[]
    for i in range(2,n+1):
        if sieve[i]:
            out.append(i)
            for j in range(i*i,n+1,i): sieve[j]=False
    return out
PRIMES=primes_upto(1000)
def analyze(rows,label):
    agg=collections.defaultdict(list)
    for r in rows:
        s=json.loads(r['starting_values']); t=sorted(json.loads(r['targets'])); n=len(t)
        if n<3: continue
        # pairwise gcd
        g1=0; tot=0; diffs=[]
        for i in range(n):
            for j in range(i+1,n):
                tot+=1
                if gcd(t[i],t[j])>1: g1+=1
                diffs.append(t[j]-t[i])
        agg['pair_gcd>1'].append(g1/tot)
        g=0
        for d in diffs: g=gcd(g,d)
        agg['gcd_all_diffs_bits'].append(g.bit_length())
        agg['diff_bits_median'].append(statistics.median(d.bit_length() for d in diffs))
        agg['target_bits_median'].append(statistics.median(x.bit_length() for x in t))
        for k in (8,16,24):
            agg[f'distinct_hi{k}'].append(len({x>>k for x in t})/n)
            agg[f'distinct_lo{k}'].append(len({x&((1<<k)-1) for x in t})/n)
        # finite differences (sorted)
        d1=[t[i+1]-t[i] for i in range(n-1)]
        d2=[abs(d1[i+1]-d1[i]) for i in range(n-2)]
        agg['d2_bits_median'].append(statistics.median(x.bit_length() for x in d2) if d2 else 0)
        # seed decomposition best remainder bits
        best=[]
        for x in t:
            bb=x.bit_length()
            for a in s:
                if a>1:
                    bb=min(bb,(x%a).bit_length(),(x//a).bit_length() if x//a else 0)
            best.append(bb)
        agg['seed_best_bits'].append(statistics.median(best))
        # smoothness: fraction of target value explained by primes<=1000
        sm=[]
        for x in t:
            y=x
            for p in PRIMES:
                while y%p==0: y//=p
            sm.append(1-y.bit_length()/max(1,x.bit_length()))
        agg['smooth_frac'].append(statistics.median(sm))
        # shared prime factors: primes dividing >=3 targets
        cnt=collections.Counter()
        for x in t:
            y=x
            for p in PRIMES:
                if y%p==0:
                    cnt[p]+=1
                    while y%p==0: y//=p
        agg['primes_in_>=3'].append(sum(1 for p,c in cnt.items() if c>=3))
        # pool 1-op hit: starts+powers<=31
        pool=set(s)|{1<<i for i in range(32)}|{1}
        hit1=0
        for x in t:
            ok=x in pool
            if not ok:
                for a in pool:
                    if x-a in pool or (a>x and a-x in pool) or (a>1 and x%a==0 and x//a in pool):
                        ok=True;break
            hit1+=ok
        agg['pool_1op_hit'].append(hit1/n)
        agg['n_targets'].append(n)
    print(f"== {label} puzzles={len(rows)}")
    for k,v in agg.items():
        print(f"{k:24s} median={statistics.median(v):.3f} mean={statistics.mean(v):.3f}")
rows=list(csv.DictReader(open('/home/hatch/workspace/user/files/practice_puzzles.csv')))
by=collections.defaultdict(list)
for r in rows: by[r['family']].append(r)
for fam,rs in sorted(by.items()): analyze(rs,fam)
formal=list(csv.DictReader(open('puzzles.csv')))[:200]
analyze(formal,'formal200')
