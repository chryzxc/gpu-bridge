// Linux, Node.js 18+. No worker startup, CLI invocation or device selection.
'use strict';
const net = require('node:net');
const {performance} = require('node:perf_hooks');

function encode(patterns) {
  if (!Array.isArray(patterns) || patterns.length < 1 || patterns.length > 16) {
    throw new RangeError('expected 1-16 literals');
  }
  const keys = [];
  const length = patterns.length;
  for (let i = 0; i < length; i++) {
    const text = patterns[i];
    if (typeof text !== 'string' || !text.length || text.length > 32) {
      throw new RangeError('invalid literal');
    }
    const key = Buffer.from(text);
    if (key.length > 32 || key.toString() !== text) throw new RangeError('invalid UTF-8 literal');
    keys.push(key);
  }
  return keys;
}

function native(data, keys) {
  // One code unit per byte, including for malformed log output.
  const text = data.toString('latin1');
  const seen = new Map();
  return keys.map(key => {
    const literal = key.toString('latin1');
    if (seen.has(literal)) return seen.get(literal);
    let n = 0;
    for (let i = text.indexOf(literal); i >= 0; i = text.indexOf(literal, i + 1)) n++;
    seen.set(literal, n);
    return n;
  });
}

function decode(frame, bytes, keys) {
  // Only the broker's one-field ASCII count response, terminated by LF.
  // Round-trip comparison also rejects duplicate fields and rounded numbers.
  const line = frame.toString('latin1');
  if (!line.endsWith('\n') || line.indexOf('\n') !== line.length - 1) return null;
  let counts;
  try { counts = JSON.parse(line).result; } catch { return null; }
  if (!Array.isArray(counts) || counts.length !== keys.length) return null;
  const seen = new Map();
  for (const [i, count] of counts.entries()) {
    const key = keys[i].toString('hex');
    if (!Number.isSafeInteger(count) || count < 0 || count > bytes - keys[i].length + 1 ||
        (seen.has(key) && seen.get(key) !== count)) return null;
    seen.set(key, count);
  }
  const spaced = `{"result": [${counts.join(', ')}]}\n`;
  const compact = JSON.stringify({result: counts}) + '\n';
  return line === spaced || line === compact ? counts : null;
}

function binarySnapshot(data, keys) {
  // One owned frame doubles as the immutable fallback snapshot.
  const offset = 9 + keys.reduce((size, key) => size + 1 + key.length, 0);
  const frame = Buffer.alloc(offset + data.length);
  frame.write('\0GB1');
  frame.writeUInt32BE(data.length, 4);
  frame[8] = keys.length;
  let pos = 9;
  for (const key of keys) {
    frame[pos++] = key.length;
    pos += key.copy(frame, pos);
  }
  frame.set(data, offset);
  return {frame, snapshot: frame.subarray(offset)};
}

function exchange(path, data, keys, binaryFrame) {
  const frame = binaryFrame ?? JSON.stringify({op: 'search', source: 'node-build', data: data.toString('hex'),
                                keys: keys.map(key => key.toString('hex'))}) + '\n';
  return new Promise(resolve => {
    const socket = new net.Socket();
    const end = performance.now() + 1000;
    const reply = Buffer.alloc(256);
    let size = 0;
    function finish(value = null) {
      clearTimeout(timer);
      socket.destroy();
      resolve(value);
    }
    const timer = setTimeout(finish, 1000);
    socket.on('error', () => finish());
    socket.on('close', () => finish());
    socket.on('data', chunk => {
      if (size + chunk.length > reply.length || performance.now() >= end) return finish();
      size += chunk.copy(reply, size);
    });
    socket.once('end', () => finish(performance.now() < end
      ? decode(reply.subarray(0, size), data.length, keys) : null));
    try {
      socket.connect({path}, () => {
        if (performance.now() >= end) return finish();
        if (binaryFrame) socket.end(frame); // Half-close; keep reading the JSON reply.
        else socket.write(frame);
      });
    } catch { finish(); }
  });
}

// Supply only a trusted, supervisor-provided session path. Never read it
// from build output. One scanner admits one concurrent submission, no queue.
function scanner(path, binary) {
  if (path !== undefined && (typeof path !== 'string' || !path.startsWith('/') ||
      path.includes('\0') || Buffer.byteLength(path) > 107 || Buffer.from(path).toString() !== path)) {
    throw new TypeError('expected a trusted absolute Linux session path');
  }
  let busy = false;
  let enabled = path !== undefined;
  return async function scan(data, patterns = ['ERROR', 'WARN', 'retry']) {
    if (!Buffer.isBuffer(data) || !data.length || data.length > 1048576) {
      throw new RangeError('expected 1 byte to 1 MiB of log output');
    }
    const keys = encode(patterns);
    if (!enabled || busy || data.length < 65536) return {via: 'node', counts: native(data, keys)};
    const {snapshot, frame} = binary ? binarySnapshot(data, keys) : {snapshot: Buffer.from(data)};
    busy = true;
    try {
      const counts = await exchange(path, snapshot, keys, frame);
      if (counts) return {via: 'session', counts};
      enabled = false;
      return {via: 'fallback', counts: native(snapshot, keys)};
    } finally {
      busy = false;
    }
  };
}

function createLogScanner(path) { return scanner(path, false); }
function createBinaryLogScanner(path) { return scanner(path, true); }

// A handle owns one immutable input. No process-wide cache or broker state.
function prepareLog(data, path) {
  if (!Buffer.isBuffer(data) || !data.length || data.length > 1048576) {
    throw new RangeError('expected 1 byte to 1 MiB of log output');
  }
  const scan = createBinaryLogScanner(path);
  const snapshot = Buffer.alloc(data.length);
  snapshot.set(data);
  return preparedInput(snapshot, scan);
}

function preparedInput(snapshot, scan) {
  const cache = new Map();
  let busy = false;
  async function batch(groups) {
    if (!snapshot) throw new Error('prepared input closed');
    if (busy) throw new Error('prepared input busy');
    busy = true;
    try {
      const size = Array.isArray(groups) ? groups.length : 0;
      if (!Number.isInteger(size) || size < 1 || size > 16) {
        throw new RangeError('expected 1-16 groups');
      }
      const rows = [];
      const unique = new Set();
      for (let i = 0; i < size; i++) {
        const row = encode(groups[i]).map(key => key.toString());
        for (const text of row) unique.add(text);
        if (unique.size > 16) throw new RangeError('at most 16 distinct literals per batch');
        rows.push(row);
      }
      // Resolve hits before eviction so a full cache can mix old and new keys.
      const answers = new Map();
      const missing = [];
      for (const text of unique) {
        if (cache.has(text)) answers.set(text, cache.get(text));
        else missing.push(text);
      }
      let via = 'cache';
      if (missing.length) {
        const result = await scan(snapshot, missing);
        via = result.via;
        missing.forEach((text, i) => answers.set(text, result.counts[i]));
      }
      for (const [text, count] of answers) {
        cache.delete(text);
        if (cache.size === 16) cache.delete(cache.keys().next().value);
        cache.set(text, count);
      }
      return {via, counts: rows.map(row => row.map(text => answers.get(text)))};
    } finally {
      busy = false;
    }
  }
  function close() {
    if (busy) throw new Error('prepared input busy');
    if (snapshot) snapshot.fill(0);
    snapshot = null;
    cache.clear();
  }
  return {batch, close};
}

module.exports = {createLogScanner, createBinaryLogScanner, prepareLog};
