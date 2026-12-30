"""按预计时长调度训练任务：在时限内放不下的任务留到下次。用法: python run_timed.py jobs_all.txt [时限分钟] [并行数]
任务清单每行为 "预计分钟<TAB>模型名 参数..."；已完成的自动跳过。"""
import sys, os, re, time, subprocess, threading
root = os.path.dirname(os.path.abspath(__file__)); os.makedirs(f'{root}/runlog/done', exist_ok=True)
limit, workers = float(sys.argv[2]) if len(sys.argv) > 2 else 116, int(sys.argv[3]) if len(sys.argv) > 3 else 2
tag = lambda j: j.replace('-', '').replace(' ', '_').replace('/', '_')
jobs = [l.rstrip('\n').split('\t') for l in open(sys.argv[1]) if l.strip()]
jobs = [(float(m), j) for m, j in jobs if not os.path.exists(f'{root}/runlog/done/{tag(j)}.log')]
t0, lock = time.time(), threading.Lock()
def work():
    while True:
        with lock:
            left = limit - (time.time() - t0) / 60
            i = next((i for i, (m, _) in enumerate(jobs) if m <= left), None)
            if i is None: return
            m, j = jobs.pop(i)
        out = subprocess.run([sys.executable, 'main.py', '--model_name', *j.split(), '--l2', '1e-6', '--num_workers', '0',
                              '--path', '../data/', '--save_final_results', '0'], cwd=f'{root}/src',
                             env={**os.environ, 'OMP_NUM_THREADS': '1'}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        txt = '\n'.join(l for l in re.split(r'[\r\n]+', out.stdout.decode('utf8', 'replace'))
                        if l.strip() and 'it/s' not in l and 'Prepare' not in l)
        ok = 'Test After' in txt
        open(f'{root}/runlog/{"done/" if ok else ""}{tag(j)}.log', 'w').write(txt)
        print('OK' if ok else 'FAIL', f'{(time.time() - t0) / 60:.0f}min', j, flush=True)
ts = [threading.Thread(target=work) for _ in range(workers)]
[t.start() for t in ts]; [t.join() for t in ts]
print('left', len(jobs), flush=True)
