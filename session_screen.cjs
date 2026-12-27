// Synthetic, hosted-only comparison. No device selection or routing changes.
'use strict';
const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {performance} = require('node:perf_hooks');
const {createLogScanner} = require('./build-log.cjs');

const patterns = ['ERROR', 'WARN', 'retry'];
const orders = [
  ['node', 'session', 'cli'], ['cli', 'session', 'node'],
  ['session', 'node', 'cli'], ['cli', 'node', 'session'],
  ['node', 'cli', 'session'], ['session', 'cli', 'node'],
];

function fresh(data) {
  const input = JSON.stringify({op: 'search', data: data.toString('hex'),
                                keys: patterns.map(key => Buffer.from(key).toString('hex'))}) + '\n';
  const reply = JSON.parse(execFileSync('/usr/bin/python3',
    ['-B', 'gpu-bridge', 'run', '--backend', 'native'],
    {cwd: __dirname, input, encoding: 'utf8', timeout: 5000, killSignal: 'SIGKILL',
     maxBuffer: 4 * 1024 * 1024}));
  assert.equal(reply.route, 'native');
  assert.equal(reply.fallback, false);
  assert.equal(reply.results.length, 1);
  return {via: 'cli', counts: reply.results[0]};
}

async function main() {
  assert.equal(process.env.BRIDGE_SCREEN_HOST, 'github-hosted');
  assert.equal(process.env.OCL_ICD_VENDORS, '/etc/OpenCL/vendors/pocl.icd');
  assert.ok(process.argv[2]);
  const scan = {node: createLogScanner(), session: createLogScanner(process.argv[2]), cli: fresh};
  const cases = [];
  for (const bytes of [65536, 262144, 1048576]) {
    const blocks = bytes / 1024;
    const block = 'INFO compile\nWARN retry\nERROR retry\nWARN retry\n'.padEnd(1023, '.') + '\n';
    const data = Buffer.from(block.repeat(blocks));
    assert.equal(data.length, bytes);
    const expected = [blocks, 2 * blocks, 3 * blocks];
    const rounds = [];
    // Discard one warm-up per size, then measure five cycles of all six orders.
    for (let i = -1; i < 30; i++) {
      const row = {};
      for (const mode of orders[i < 0 ? 0 : i % orders.length]) {
        const start = performance.now();
        const result = await scan[mode](data, patterns);
        row[mode] = performance.now() - start;
        assert.equal(result.via, mode);
        assert.deepEqual(result.counts, expected);
      }
      if (i >= 0) rounds.push(row);
    }
    cases.push({bytes, rounds});
  }
  process.stdout.write(JSON.stringify(cases) + '\n');
}

main().catch(error => { console.error(error); process.exitCode = 1; });
