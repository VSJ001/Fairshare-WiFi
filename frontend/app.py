from flask import Flask, render_template, jsonify, Response, request
import subprocess, sys, os, json

app = Flask(__name__)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/run', methods=['POST'])
def run():
    d    = request.json or {}
    exps = d.get('experiments', [1, 2, 3, 4, 5])
    args = ['--exp'] + [str(e) for e in exps]
    args += ['--sim-time',  str(d.get('sim_time',  100.0))]
    args += ['--link-mbps', str(d.get('link_mbps', 5.0))]
    args += ['--queue',     str(d.get('queue',     50))]
    args += ['--seed',      str(d.get('seed',      42))]
    args += ['--no-plots']

    def gen():
        proc = subprocess.Popen(
            [sys.executable, '-u', 'run_experiments.py'] + args,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=PROJECT_ROOT, text=True, bufsize=1
        )
        for line in iter(proc.stdout.readline, ''):
            yield f"data: {json.dumps({'type': 'log', 'text': line.rstrip()})}\n\n"
        proc.wait()
        yield f"data: {json.dumps({'type': 'done', 'code': proc.returncode})}\n\n"

    return Response(gen(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

@app.route('/api/results')
def results():
    rd  = os.path.join(PROJECT_ROOT, 'results')
    out = {}
    for k, f in [('exp1', 'exp1_summary.json'), ('exp2', 'exp2_summary.json'),
                  ('exp3', 'exp3_summary.json'), ('exp4', 'exp4_summary.json'),
                  ('exp5', 'exp5_sweep.json')]:
        p = os.path.join(rd, f)
        out[k] = json.load(open(p)) if os.path.exists(p) else None
    return jsonify(out)

@app.route('/api/tests', methods=['POST'])
def tests():
    def gen():
        proc = subprocess.Popen(
            [sys.executable, '-u', 'run_tests.py'],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=PROJECT_ROOT, text=True, bufsize=1
        )
        for line in iter(proc.stdout.readline, ''):
            yield f"data: {json.dumps({'type': 'log', 'text': line.rstrip()})}\n\n"
        proc.wait()
        yield f"data: {json.dumps({'type': 'done', 'code': proc.returncode})}\n\n"

    return Response(gen(), mimetype='text/event-stream',
                    headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})

if __name__ == '__main__':
    app.run(debug=True, port=5000, threaded=True)
