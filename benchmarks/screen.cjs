'use strict';
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {performance} = require('node:perf_hooks');
const path = require('node:path');

function native({text, patterns}) {
  return patterns.map(key => {
    let hits = 0;
    for (let i = text.indexOf(key); i !== -1; i = text.indexOf(key, i + 1)) hits++;
    return hits;
  });
}

function cli(job) {
  const result = JSON.parse(execFileSync(path.join(__dirname, '..', 'gpu-bridge'), ['route'], {
    input: JSON.stringify(job) + '\n', encoding: 'utf8', timeout: 6000, killSignal: 'SIGKILL'
  }));
  assert.equal(result.status, 'native');
  assert.equal(result.saved_ms, null);
  return result.counts;
}

function summary(ms) {
  ms.sort((a, b) => a - b);
  return {median_ms: (ms[14] + ms[15]) / 2, p95_ms: ms[28]};
}

function compare(text, patterns, expected) {
  const job = {text, patterns};
  const times = {node: [], cli: []};
  for (let i = 0; i < 30; i++) {
    for (const mode of i % 2 ? ['cli', 'node'] : ['node', 'cli']) {
      const start = performance.now();
      const counts = mode === 'node' ? native(job) : cli(job);
      times[mode].push(performance.now() - start);
      assert.deepEqual(counts, expected);
    }
  }
  return {pairs: times.node.length, bytes: Buffer.byteLength(text),
          node: summary(times.node), cli: summary(times.cli)};
}

console.log(JSON.stringify({
  logs: compare('INFO ok\nWARN café\nERROR retry\n'.repeat(1500),
                ['ERROR', 'café', 'timeout'], [1500, 1500, 0]),
  source: compare('function f(x) { return x + 1; }\n'.repeat(1500),
                  ['function ', 'return ', 'throw '], [1500, 1500, 0]),
  dense: compare('ababa|'.repeat(8000), ['aba', 'ba', 'zz'], [16000, 16000, 0])
}));
