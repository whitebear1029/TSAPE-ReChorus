"""补充分析（需先完成训练）。用法: python analyze.py [数据集]
1) 按用户重抽样（bootstrap）给出各模型相对 SASRec 的 NDCG@10 差值的 95% 区间（先对随机种子取平均）；
2) 打乱测试时的时间间隔，看 NDCG@10 掉多少，判断模型是否真的在用时间；
3) 统计时间编码在“同一位置、不同序列”之间的变化幅度。"""
import sys, os, glob, json, pickle, argparse, importlib
import numpy as np, torch
root = os.path.dirname(os.path.abspath(__file__)); os.chdir(root + '/src'); sys.path.insert(0, '.')
from torch.utils.data import DataLoader
torch.set_num_threads(1)
DS = sys.argv[1] if len(sys.argv) > 1 else 'ML_1MTOPK'
ml = DS == 'ML_1MTOPK'; lr = '1e-3' if ml else '1e-4'; mt = ['--max_time', '300'] if ml else []
T = ['--num_heads', '1', '--use_proj', '0', *mt]; X = [*T, '--time_scale', 'log', '--encoder_init', 'xavier']
CFG = {'GRU4Rec': ('GRU4Rec', [], '1e-3'), 'SASRec': ('SASRec', ['--num_heads', '1'], lr), 'TiSASRec': ('TiSASRec', ['--num_heads', '1'], lr),
       'TSAPE-无时间编码': ('TSAPE', [*T, '--use_interval', '0'], lr), 'TSAPE-原版': ('TSAPE', T, lr),
       'TSAPE-改进': ('TSAPE', X, lr), 'TSAPE-改进-不用请求时间': ('TSAPE', [*X, '--use_request_time', '0'], lr)}
if not ml: CFG.update({'TSAPE-仅改缩放': ('TSAPE', [*T, '--time_scale', 'log'], lr), 'TSAPE-仅改初始化': ('TSAPE', [*T, '--encoder_init', 'xavier'], lr)})
if ml: CFG.update({f'消融-{n}': ('TSAPE', [*X, *a], lr) for n, a in [('去位置编码', ['--use_pos', '0']), ('去卷积', ['--use_cnn', '0']), ('去SE', ['--use_se', '0']), ('去卷积和SE', ['--use_cnn', '0', '--use_se', '0'])]})
Y = ['--use_cnn', '0', '--use_se', '0']; CFG.update({'消融-去卷积和SE': ('TSAPE', [*X, *Y], lr), '精简版-自适应融合': ('TSAPE', [*X, *Y, '--use_pos', '2'], lr)})
corpora = {}
def load(name, extra, lr, seed):
    M = getattr(importlib.import_module(f'models.sequential.{name}'), name); p = argparse.ArgumentParser()
    R = getattr(importlib.import_module(f'helpers.{M.reader}'), M.reader)
    B = getattr(importlib.import_module(f'helpers.{M.runner}'), M.runner)
    for f in (R.parse_data_args, B.parse_runner_args, M.parse_model_args): p = f(p)
    a, _ = p.parse_known_args([*extra, '--lr', lr, '--l2', '1e-6', '--path', '../data/', '--dataset', DS, '--num_workers', '0'])
    a.device = torch.device('cpu')
    a.model_path = f'../model/{name}/' + '__'.join([name, DS, str(seed)] + [f'{k}={getattr(a, k)}' for k in ['lr', 'l2'] + M.extra_log_args]) + '.pt'
    log = glob.glob(a.model_path.replace('../model', '../log').replace('.pt', '.txt'))
    if not log or 'Test After' not in open(log[0]).read(): return None
    if M.reader not in corpora: corpora[M.reader] = pickle.load(open(f'../data/{DS}/{M.reader}.pkl', 'rb'))
    m = M(a, corpora[M.reader]); m.load_model(); m.eval()
    d = M.Dataset(m, corpora[M.reader], 'test'); d.prepare(); return m, d
def ndcg(m, d, shuffle=False):
    out = []
    rng = np.random.RandomState(0); spread = []
    with torch.no_grad():
        for b in DataLoader(d, batch_size=512, shuffle=False, collate_fn=d.collate_batch):
            if shuffle:  # 每条序列内部的有效间隔随机重排成别人的间隔
                x, L = b['intervals'], b['lengths']; pool = torch.cat([x[i, :L[i]] for i in range(len(L))])
                pool = pool[torch.as_tensor(rng.permutation(len(pool)))]; k = 0; x = x.clone()
                for i in range(len(L)): x[i, :L[i]] = pool[k:k + L[i]]; k += int(L[i])
                b['intervals'] = x
            s = m(b)['prediction'].numpy(); r = (s[:, 1:] >= s[:, :1]).sum(1) + 1
            out.append(np.where(r <= 10, 1 / np.log2(r + 1), 0))
            if 'intervals' in b and hasattr(m, 'interval_encoder') and not shuffle:
                full = b['lengths'] == 20
                if full.any(): spread.append(m.interval_encoder(b['intervals'][full].float()))
    if spread:
        o = torch.cat(spread); ndcg.spread = ((o - o.mean(0)).norm(dim=-1).mean() / o.norm(dim=-1).mean()).item()
    else: ndcg.spread = None
    return np.concatenate(out)
S, res = {}, {}
for n, (name, extra, l) in CFG.items():
    v, sh, sp = [], [], []
    for s in range(3):
        z = load(name, extra, l, s)
        if z is None: continue
        res.setdefault('参数量', {})[n] = sum(p.numel() for p in z[0].parameters())
        v.append(ndcg(*z)); sp.append(ndcg.spread); users = np.asarray(z[1].data['user_id'])
        if ndcg.spread is not None: sh.append(np.mean([ndcg(*z, shuffle=True).mean()]))
    if v:
        S[n] = np.mean(v, 0); res[n] = dict(seeds=[float(x.mean()) for x in v])
        if sh: res[n].update(shuffled=[float(x) for x in sh], spread=sp)
u, inv = np.unique(users, return_inverse=True); cnt = np.bincount(inv); rng = np.random.RandomState(0)
W = rng.multinomial(len(u), np.ones(len(u)) / len(u), size=5000)
def boot(a, b):
    d = np.bincount(inv, S[a] - S[b]); x = (W @ d) / (W @ cnt); return [float((S[a] - S[b]).mean()), *map(float, np.percentile(x, [2.5, 97.5]))]
for a in S:
    if a != 'SASRec': res[a]['diff_vs_SASRec'] = boot(a, 'SASRec')
res['TSAPE-改进']['diff_vs_原版'] = boot('TSAPE-改进', 'TSAPE-原版'); res['TSAPE-改进']['diff_vs_TiSASRec'] = boot('TSAPE-改进', 'TiSASRec')
N = 'TSAPE-改进-不用请求时间'; res[N]['diff_vs_TiSASRec'] = boot(N, 'TiSASRec'); res['TSAPE-改进']['diff_vs_不用请求时间'] = boot('TSAPE-改进', N)
for a in S:
    if a.startswith(('消融-', '精简版')) or a == 'TSAPE-无时间编码': res[a]['diff_vs_改进'] = boot(a, 'TSAPE-改进')
res['精简版-自适应融合']['diff_vs_精简版'] = boot('精简版-自适应融合', '消融-去卷积和SE')
json.dump(res, open(f'{root}/analysis_{DS}.json', 'w'), ensure_ascii=False, indent=1)
print(DS, 'users', len(u), 'cases', len(users)); [print(k, v) for k, v in res.items()]
