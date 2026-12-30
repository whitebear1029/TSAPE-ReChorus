"""画报告用图：python figs.py [字体文件夹]，输出到 figs/（需先跑完训练、summary.py 和 analyze.py）
字体文件夹里放 FandolSong-Regular.otf 和 lmroman12-regular.otf；不提供时使用系统的中文字体。模型结构图在报告里用 LaTeX 绘制。"""
import json, os, sys, glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt; from matplotlib import font_manager as fm
fam = ['Noto Serif CJK SC', 'Noto Serif CJK JP', 'Noto Sans CJK SC', 'Noto Sans CJK JP', 'SimSun']
if len(sys.argv) > 1:
    fam = []
    for n in ('lmroman12-regular.otf', 'FandolSong-Regular.otf'):
        p = os.path.join(sys.argv[1], n); fm.fontManager.addfont(p); fam.append(fm.FontProperties(fname=p).get_name())
plt.rcParams.update({'font.family': fam, 'font.size': 10, 'axes.titlesize': 10, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'axes.unicode_minus': False})
os.makedirs('figs', exist_ok=True)
G, GY = '#006A38', '#808080'
def save(f, n): f.savefig(f'figs/{n}.png', dpi=400, bbox_inches='tight', pad_inches=.03, facecolor='white'); plt.close(f)

def fig_interval():
    b = [-1, 0, 60, 3600, 86400, 2592000, 31536000, 1e12]; lab = ['0', '≤1 分钟', '≤1 小时', '≤1 天', '≤30 天', '≤1 年', '>1 年']
    f, ax = plt.subplots(1, 2, figsize=(6.3, 2.5), sharey=True)
    for a, d, t in zip(ax, ['Grocery_and_Gourmet_Food', 'ML_1MTOPK'], ['(a) Grocery', '(b) MovieLens-1M']):
        x = pd.concat([pd.read_csv(f'data/{d}/{s}.csv', sep='\t', usecols=['user_id', 'time']) for s in ['train', 'dev', 'test']]).sort_values(['user_id', 'time'])
        g = x.groupby('user_id').time.diff().dropna(); v = pd.cut(g, b).value_counts(normalize=True, sort=False).values * 100
        a.bar(range(7), v, .6, color='#d9d9d9', edgecolor='black', linewidth=.6); a.set_xticks(range(7), lab, fontsize=8.5, rotation=35, ha='right', rotation_mode='anchor'); a.set_ylim(0, 50); a.set_xlabel(t); a.tick_params(axis='x', length=0)
        for i, z in enumerate(v):
            if z > 0: a.text(i, z + .8, f'{z:.1f}', ha='center', fontsize=8.5)
    ax[0].set_ylabel('占比 (%)'); f.tight_layout(); save(f, 'interval')

R = json.load(open('analysis_ML_1MTOPK.json')); Q = json.load(open('analysis_Grocery_and_Gourmet_Food.json'))
def fig_main():
    f, ax = plt.subplots(1, 2, figsize=(6.3, 2.9)); K = ['GRU4Rec', 'SASRec', 'TiSASRec', 'TSAPE-原版', 'TSAPE-改进', '消融-去卷积和SE']; L = ['GRU4Rec', 'SASRec', 'TiSASRec', 'TSAPE（论文设计）', 'TSAPE（改进版）', 'TSAPE（精简版）']
    for a, r, t in zip(ax, [Q, R], ['(a) Grocery', '(b) MovieLens-1M']):
        for i, k in enumerate(K):
            s = np.round(r[k]['seeds'], 4); y = 5 - i; c = G if '改进' in k or '消融' in k else 'black'
            a.plot(s, [y] * len(s), 'o', ms=4.5, mfc='white', mec=c, mew=.9); a.plot([s.mean()] * 2, [y - .25, y + .25], color=c, lw=1.6)
            a.text(s.mean(), y + .31, f'{s.mean():.4f}', ha='center', fontsize=8.5)
        a.set_yticks(range(6), L[::-1]); a.set_ylim(-.5, 5.75); a.set_xlabel(f'NDCG@10\n{t}'); a.tick_params(axis='y', length=0); a.margins(x=.14)
    ax[1].set_yticklabels([]); f.tight_layout(); save(f, 'main_result')

def fig_shuffle():
    f, a = plt.subplots(figsize=(6.3, 2.8)); x = 0; tick = []
    for k, n in [('TSAPE-原版', '论文设计'), ('TSAPE-改进-不用请求时间', '改进版（不用请求时间）'), ('TSAPE-改进', '改进版（使用请求时间）')]:
        for i, (p, q) in enumerate(zip(R[k]['seeds'], R[k]['shuffled'])):
            l = not tick and not i
            a.plot([x, x], [p, q], color='#999999', lw=.9, zorder=1); a.plot(x, q, 's', mfc='white', mec='black', mew=.9, ms=5.5, zorder=2, label='打乱间隔' if l else None); a.plot(x, p, 'o', color=G, ms=5.5, zorder=3, label='真实间隔' if l else None)
            a.text(x, q - .0021, f'{q - p:+.4f}'.replace('-', '−'), fontsize=8.5, ha='center', va='top'); a.text(x, .3905, f'种子 {i}', ha='center', fontsize=8.5); x += 1.15
        tick.append((x - 2.3, n)); x += .45
    a.set_xticks([t[0] for t in tick], [t[1] for t in tick]); a.tick_params(axis='x', length=0); a.set_ylim(.388, .466); a.set_xlim(-.65, x - .95); a.set_ylabel('NDCG@10')
    h, l = a.get_legend_handles_labels(); a.legend(h[::-1], l[::-1], frameon=False, ncol=2, loc='upper left', fontsize=9, handletextpad=.2); save(f, 'shuffle')
if __name__ == '__main__': fig_interval(); fig_main(); fig_shuffle()
