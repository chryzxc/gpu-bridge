// Stream one build through the native scanner. Never submit log bytes to a session.
'use strict';
const {createLogScanner} = require('./build-log.cjs');
const literals = ['ERROR', 'WARN', 'retry'];
const overlap = Math.max(...literals.map(text => Buffer.byteLength(text))) - 1;

async function summarize(input) {
  const scan = createLogScanner();
  const totals = literals.map(() => 0);
  const capacity = 64 * 1024;
  const block = Buffer.alloc(capacity + overlap);
  let prefix = 0;
  let used = 0;
  let bytes = 0;

  async function flush() {
    const {counts} = await scan(block.subarray(0, used), literals);
    // A short literal can fit entirely inside the retained suffix. Count only
    // matches ending in new bytes, including those straddling the boundary.
    const previous = prefix ? await scan(block.subarray(0, prefix), literals) : null;
    for (let i = 0; i < totals.length; i++) {
      totals[i] += counts[i] - (previous ? previous.counts[i] : 0);
    }
    prefix = Math.min(overlap, used);
    block.copy(block, 0, used - prefix, used);
    used = prefix;
  }

  for await (const chunk of input) {
    bytes += chunk.length;
    if (!Number.isSafeInteger(bytes)) throw new RangeError('log too long');
    for (let start = 0; start < chunk.length;) {
      const stop = Math.min(chunk.length, start + capacity + prefix - used);
      const n = chunk.copy(block, used, start, stop);
      used += n;
      start += n;
      if (used === capacity + prefix) await flush();
    }
  }
  if (used > prefix) await flush();
  return {via: 'node', bytes, ...Object.fromEntries(literals.map((key, i) => [key, totals[i]]))};
}

async function main(args) {
  if (args.length && (args.length !== 1 || args[0] !== '--markdown')) {
    process.stderr.write('usage: node build-report.cjs [--markdown]\n');
    process.exitCode = 2;
    return;
  }
  const result = await summarize(process.stdin);
  const markdown = `### Build log literals (Node CPU, ${result.bytes} bytes)\n\n` +
    literals.map(key => '`' + key + '`: ' + result[key]).join(' · ');
  process.stdout.write((args.length ? markdown : JSON.stringify(result)) + '\n');
}

function fail() { process.exitCode = 1; }
process.stdout.on('error', fail);
main(process.argv.slice(2)).catch(fail);
