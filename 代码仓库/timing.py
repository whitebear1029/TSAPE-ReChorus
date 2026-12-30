"""同一环境下交替测量各模型的训练速度（每批毫秒）。用法: python timing.py [数据集]"""
import sys, os
sys.argv = ['analyze.py', sys.argv[1] if len(sys.argv) > 1 else 'ML_1MTOPK']
root_ = os.path.dirname(os.path.abspath(__file__))
exec(open(root_ + '/analyze.py').read().split('S, res = {}, {}')[0])
import time
def step(n):
    name, extra, l = CFG[n]; m, _ = load(name, extra, l, 0); m.train(); d = type(m).Dataset(m, corpora[m.reader], 'train'); d.prepare(); d.actions_before_epoch()
    b = []
    for i, x in enumerate(DataLoader(d, batch_size=256, shuffle=True, collate_fn=d.collate_batch)):
        b.append(x)
        if i == 39: break
    return m, torch.optim.Adam(m.customize_parameters(), lr=1e-4), b, len(d) / 256
K = ['SASRec', 'TiSASRec', 'TSAPE-改进', '消融-去卷积和SE', '精简版-自适应融合']; Z = {k: step(k) for k in K}; T_ = {k: [] for k in K}
for r in range(5):
    for k in K:
        m, o, b, _ = Z[k]; t = time.time()
        for x in b: o.zero_grad(); m.loss(m(x)).backward(); o.step()
        T_[k].append((time.time() - t) / len(b) * 1000)
for k in K: print(k, '每批 %.1f 毫秒（中位数），约合每轮 %.0f 秒' % (np.median(T_[k]), np.median(T_[k]) * Z[k][3] / 1000), '参数量', sum(p.numel() for p in Z[k][0].parameters()))
