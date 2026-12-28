// Invoked by the hosted CPU screen with a fresh native session.
'use strict';
const assert = require('node:assert/strict');
const net = require('node:net');
const {once} = require('node:events');
const {createLogScanner, createBinaryLogScanner, prepareLog} = require('../node/build-log.cjs');

async function main(path) {
  const scan = createLogScanner(path);
  const small = Buffer.from('aaa café WARN retry ERROR retry');
  assert.deepEqual(await scan(small), {via: 'node', counts: [1, 1, 2]});
  assert.deepEqual(await scan(small, ['aa', 'café', 'aa']),
                   {via: 'node', counts: [2, 1, 2]});
  for (const bad of [[], [''], ['é'.repeat(17)], ['\ud800'], Array(17).fill('a'), Array(1)]) {
    await assert.rejects(scan(small, bad), RangeError);
  }
  await assert.rejects(scan(Buffer.alloc(0)), RangeError);
  await assert.rejects(scan(Buffer.alloc(1048577)), RangeError);
  assert.throws(() => createLogScanner('relative'), TypeError);

  const log = Buffer.alloc(65536, 32);
  small.copy(log);
  assert.equal((await scan(log.subarray(1))).via, 'node');
  assert.equal((await createLogScanner()(log)).via, 'node');
  const pending = scan(log, ['aa', 'café', 'aa']);
  assert.deepEqual(await scan(log), {via: 'node', counts: [1, 1, 2]});
  assert.deepEqual(await pending, {via: 'session', counts: [2, 1, 2]});
  assert.deepEqual(await scan(log), {via: 'session', counts: [1, 1, 2]});

  const binary = createBinaryLogScanner(path);
  assert.equal((await binary(small)).via, 'node');
  const large = Buffer.alloc(1048576, 32);
  large[0] = 255;
  large.write('aaacafé\0\n', 1);
  const raw = binary(large, ['aa', 'café', '\0\n', 'aa']);
  large.fill(32);
  assert.deepEqual(await raw, {via: 'session', counts: [2, 1, 1, 2]});

  const input = Buffer.from(log);
  const prepared = prepareLog(input, path);
  input.fill(32);
  const groups = [['aa', 'WARN'], ['café', 'aa'], ['aa', 'WARN']];
  await assert.rejects(prepared.batch([['aa'], []]), RangeError);
  await assert.rejects(prepared.batch([Array.from({length: 16}, (_, i) => String(i)), ['x']]), RangeError);
  const first = prepared.batch(groups);
  groups[0][0] = 'changed';
  assert.throws(() => prepared.close(), /busy/);
  await assert.rejects(prepared.batch([['aa']]), /busy/);
  const result = await first;
  assert.deepEqual(result, {via: 'session', counts: [[2, 1], [1, 2], [2, 1]]});
  result.counts[0][0] = 0;
  assert.equal(result.counts[2][0], 2);
  assert.deepEqual(await prepared.batch([['WARN', 'aa', 'aa']]),
                   {via: 'cache', counts: [[1, 2, 2]]});
  assert.deepEqual(await prepared.batch([['aa', 'retry'], ['ERROR']]),
                   {via: 'session', counts: [[2, 2], [1]]});
  prepared.close();
  prepared.close();
  await assert.rejects(prepared.batch([['aa']]), /closed/);
  assert.throws(() => prepareLog(Buffer.alloc(0)), RangeError);
  const local = prepareLog(small);
  await assert.rejects(local.batch([]), RangeError);
  await assert.rejects(local.batch(Array(17).fill(['a'])), RangeError);
  assert.equal((await local.batch([Array.from({length: 16}, (_, i) => String(i))])).via, 'node');
  assert.equal((await local.batch([['aa']])).via, 'node');
  assert.equal((await local.batch([['0']])).via, 'node'); // oldest entry evicted
  local.close();

  // A partial frame, conflicting duplicates, impossible count or extra
  // response must not replace the local answer. Use synthetic bytes only.
  const badPath = path + '-fixture';
  const disconnected = prepareLog(log, badPath);
  assert.deepEqual(await disconnected.batch([['aa'], ['aa', 'retry']]),
                   {via: 'fallback', counts: [[2], [2, 2]]});
  assert.equal((await disconnected.batch([['WARN']])).via, 'node');
  disconnected.close();
  const offline = createBinaryLogScanner(badPath);
  assert.deepEqual(await offline(log), {via: 'fallback', counts: [1, 1, 2]});
  assert.equal((await offline(log)).via, 'node');
  const missing = createLogScanner(badPath);
  assert.deepEqual(await missing(log), {via: 'fallback', counts: [1, 1, 2]});
  // Check the actual wire format, not just the shared session route label.
  const chunks = [];
  const capture = net.createServer({allowHalfOpen: true}, socket => {
    socket.on('data', chunk => chunks.push(chunk));
    socket.on('end', () => socket.end('{"result":[2,1]}\n'));
  });
  capture.listen(badPath);
  await once(capture, 'listening');
  try {
    const result = await createBinaryLogScanner(badPath)(log, ['aa', 'WARN']);
    assert.deepEqual(result, {via: 'session', counts: [2, 1]});
    const prefix = Buffer.from([0, 71, 66, 49, 0, 1, 0, 0, 2, 2, 97, 97, 4, 87, 65, 82, 78]);
    assert.deepEqual(Buffer.concat(chunks), Buffer.concat([prefix, log]));
  } finally {
    await new Promise(resolve => capture.close(resolve));
  }
  const replies = ['{"error":"busy"}\n', ' '.repeat(257), null,
                   '{"result":[0,0]}', '{"result":[2,1]}\n', '{"result":[65536,65536]}\n',
                   '{"result":[0,0],"result":[0,0]}\n', '{"result":[0,0]}\n{}\n'];
  const server = net.createServer(socket => {
    socket.on('error', () => {});
    socket.on('data', chunk => {
      if (chunk.includes(10)) {
        const reply = replies.shift();
        if (reply !== null) socket.end(reply); // null: wait for client timeout
      }
    });
  });
  server.listen(badPath);
  await once(server, 'listening');
  try {
    for (let i = replies.length; i > 0; i--) {
      const other = createLogScanner(badPath);
      const data = Buffer.from(log);
      const result = other(data, ['aa', 'aa']);
      data.fill(32);
      assert.deepEqual(await result, {via: 'fallback', counts: [2, 2]});
      assert.equal((await other(log)).via, 'node');
    }
    assert.equal(replies.length, 0);
  } finally {
    server.close();
  }
}

main(process.argv[2]).catch(error => { console.error(error); process.exitCode = 1; });
