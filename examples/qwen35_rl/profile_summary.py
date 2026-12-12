"""Summarize completed two-rank steps, skipping the first warm-up update."""
import csv
import json
import sys
from pathlib import Path

fields = ('vllm.generate_rpc', 'rollout_seconds', 'rollout_wait_seconds',
          'update_seconds', 'weight_sync', 'step_seconds', 'action_tokens',
          'trainer_peak_allocated_bytes')
rows = {}
for path in Path(sys.argv[1]).glob('profile/qwen35/*/records.jsonl'):
    for line in path.read_text().splitlines():
        event = json.loads(line)
        data = event['data']
        name = data.get('name')
        if name in fields and not data.get('failed'):
            key = (event['update_step'], event['rank'])
            row = rows.setdefault(key, {})
            value = data.get('value', data.get('duration_seconds'))
            row[name] = row.get(name, 0) + value
writer = csv.writer(sys.stdout)
writer.writerow(['step', 'rank', *fields, 'global_action_tokens_per_gpu_second'])
count = 0
for step in sorted({step for step, rank in rows if step > 0}):
    pair = [rows.get((step, rank), {}) for rank in range(2)]
    if not all(set(fields) <= row.keys() for row in pair):
        raise SystemExit(f'Incomplete profile for step {step}')
    elapsed = max(row['step_seconds'] for row in pair)
    throughput = sum(row['action_tokens'] for row in pair) / (2 * elapsed)
    for rank, row in enumerate(pair):
        writer.writerow([step, rank, *(row[k] for k in fields), throughput])
    count += 1
if not count:
    raise SystemExit('No complete post-warmup steps')
