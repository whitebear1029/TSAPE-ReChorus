# 汇总 runlog/done 的结果 -> results.csv；用法: python summary.py
import re,glob,os,csv
rows=[]
for f in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),'runlog/done/*.log'))):
    s=open(f).read(); g=lambda k:dict(x.split(':') for x in re.search(k+r' +After Training: \((.*?)\)',s).group(1).split(','))
    d,t=g('Dev'),g('Test'); ep=re.findall(r'^Epoch +\d+ .*?\[([\d.]+) s\]',s,re.M)
    rows.append(dict(run=os.path.basename(f)[:-4],best=re.search(r'Best Iter\(dev\)= +(\d+)',s).group(1),sec_per_epoch=round(sum(map(float,ep))/len(ep),1),
      **{'dev_'+k:d[k] for k in('HR@5','NDCG@5','HR@10','NDCG@10')},**{'test_'+k:v for k,v in t.items()}))
out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results.csv')
w=csv.DictWriter(open(out,'w',newline=''),rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows: print(r['run'].replace('_num_heads_1','').replace('_random_seed',' s')[:110],'|',r['best'],r['sec_per_epoch'],'dev',r['dev_NDCG@5'],'test HR10',r['test_HR@10'],'N10',r['test_NDCG@10'])
