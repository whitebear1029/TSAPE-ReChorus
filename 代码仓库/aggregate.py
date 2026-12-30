"""把 results.csv 按“数据集 + 配置”合并，给出各随机种子的测试指标、均值和标准差。用法: python aggregate.py"""
import re, csv, statistics as st
from collections import defaultdict
D = defaultdict(dict)
for r in csv.DictReader(open('results.csv')):
    n = r['run']; g = lambda k, d: (re.search(k + r'_([a-z0-9]+)', n) or [0, d])[1]
    ds = 'ML-1M' if 'ML_1M' in n else 'Grocery'
    key = (ds, n.split('_')[0], 'lr' + g('lr', '?'))
    if key[1] == 'TSAPE':
        key += tuple(f'{k}={g(p, d)}' for k, p, d in (('interval', 'use_interval', '1'), ('req', 'use_request_time', '1'), ('scale', 'time_scale', 'linear'),
               ('init', 'encoder_init', 'official'), ('pos', 'use_pos', '1'), ('cnn', 'use_cnn', '1'), ('se', 'use_se', '1'), ('proj', 'use_proj', '1')))
    D[key][g('random_seed', '0')] = r
if __name__ == '__main__':
    for k in sorted(D):
        v = [D[k][s] for s in sorted(D[k])]; f = lambda c: [float(x[c]) for x in v]
        ms = lambda c: f'{st.mean(f(c)):.4f}±{st.stdev(f(c)) if len(v) > 1 else 0:.4f}'
        print(' '.join(k), '| seeds', ''.join(sorted(D[k])), '| dev', ms('dev_NDCG@5'), '| HR10', ms('test_HR@10'), '| N10', ms('test_NDCG@10'), f('test_NDCG@10'))
