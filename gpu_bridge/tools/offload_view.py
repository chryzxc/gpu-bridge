"""Pipe trusted supervisor JSON lines (status, seconds, optional peak) to this viewer. Pass a new HTML output path."""
import math
import json, pathlib, sys, tempfile, os
from collections import Counter,deque


counts=Counter()
rows=deque(maxlen=50)
def valid(n):
    return type(n) in (int,float) and 0<=n<1e9 and math.isfinite(n)

sensors = ''
sample_count = 0
peaks = {}
METRICS = (('cpu', 'CPU', '%'), ('busy', 'GPU', '%'),
           ('used', 'VRAM', ' MiB'), ('temp', 'temperature', ' °C'))


def host_sample(event):
    global sample_count, sensors
    sample_count += 1
    current = []
    high = []
    for key, label, unit in METRICS:
        value = event.get(key)
        suspended = key != 'cpu' and event.get('suspended') is True
        reading = 'suspended' if suspended and key == 'busy' else '—'
        if not suspended and valid(value) and (unit != '%' or value <= 100):
            reading = f'{value:g}{unit}'
            peaks[key] = max(peaks.get(key, value), value)
        maximum = f'{peaks[key]:g}{unit}' if key in peaks else '—'
        current.append(f'{label} {reading}')
        high.append(f'Peak {label} {maximum}')
    noun = 'sample' if sample_count == 1 else 'samples'
    sensors = (f'<p>Latest host reading · {" · ".join(current)}</p>'
               f'<p>{sample_count} host {noun} · {" · ".join(high)}</p>')


def record(line):
    try:
        event=json.loads(line)
        if isinstance(event,dict) and event.get('sample') is True:
            host_sample(event)
            return
        t=event['seconds']
        if not valid(t): raise ValueError
        label={'verified':'GPU verified','native':'CPU fallback','retry':'Trial failed','timeout':'Timed out'}.get(event['status'],'Unknown')
        peak=event.get('peak')
    except (TypeError,ValueError,KeyError,RecursionError):
        label,t,peak='Invalid record',None,None
    counts[label]+=1
    duration=f'{t:.3f} s' if t is not None else '—'
    temp=f'{peak:g} °C' if valid(peak) else '—'
    color='mint' if label=='GPU verified' else 'amber'
    rows.appendleft(f'<tr><td>{counts.total():02}</td><td class="{color}">{label}</td><td>{duration}</td><td>{temp}</td></tr>')

def publish(active):
    gpu,cpu=counts['GPU verified'],counts['CPU fallback']
    failures = (f"Timeouts: {counts['Timed out']} · Failed trials: {counts['Trial failed']} · "
                f"Invalid or unknown: {counts['Invalid record'] + counts['Unknown']}")
    refresh='<meta http-equiv="refresh" content="2">' if active else ''
    state='Waiting for results · refresh 2 s' if active else 'Recorded results · offline'
    with tempfile.NamedTemporaryFile(mode='w',dir=out.parent,delete=False,encoding='utf8') as f:
        f.write(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content='width=device-width, initial-scale=1'>{refresh}<title>GPU Bridge · Offload monitor</title>
<style>body{{background:#10181b;color:#eef5f4;font:16px/1.6 'Segoe UI',Arial,sans-serif;margin:5vw auto;width:min(92%,860px)}}header,section{{display:flex;gap:8px 24px;flex-wrap:wrap;justify-content:space-between}}header,p,th{{color:#acc1c6;font-size:14px}}h1{{font-size:26px;margin:30px 0 12px}}section{{justify-content:start;padding:14px 0;border-block:1px solid #3d5156}}.mint{{color:#74ebc0}}.amber{{color:#ffca81}}table{{width:100%;border-collapse:collapse;margin:28px 0;font:clamp(12px,2vw,15px) monospace}}td,th{{text-align:right;padding:12px 2px;border-bottom:1px solid #304146}}:is(td,th):nth-child(-n+2){{text-align:left}}th{{font:13px Arial}}</style>
<header><b>GPU BRIDGE / LAB</b><span>{state}</span></header><h1>Offload monitor</h1>{sensors}
<section><b class=mint>{gpu} GPU verified</b><b>{cpu} CPU fallback</b><b>{counts.total()-gpu-cpu} unverified</b></section>
<p>{failures}</p>
<table><thead><tr><th>Run</th><th>Outcome</th><th>Elapsed</th><th>Peak temp</th></tr></thead><tbody>{''.join(rows) or '<tr><td colspan=4>No results</td></tr>'}</tbody></table>
<p>Latest 50 results, newest first. GPU verified means the supplied record reports that the lab worker exited cleanly and its result matched the CPU. Elapsed time includes setup and verification, not just GPU computation.</p><p>Source: supplied trial records only. Host activity does not prove offloading. This viewer does not control routing.</p></html>""")
    os.replace(f.name,out)

if __name__ == '__main__':
    if len(sys.argv) != 2 or pathlib.Path(sys.argv[1]).suffix != '.html':
        sys.exit('Pass a new .html path in a private directory')
    out = pathlib.Path(sys.argv[1])
    try:
        out.touch(mode=0o600, exist_ok=False)
        publish(True)
        for line in sys.stdin:
            record(line)
            publish(True)
        publish(False)
    except OSError as error:
        sys.exit(f'Cannot write report: {error.strerror}')