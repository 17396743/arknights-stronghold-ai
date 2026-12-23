// Deliberately runs only SessionTracker. No LiveCapture, native process or game is involved.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const esbuild = require('esbuild');

const ref = path.resolve(process.env.STRONGHOLD_REF_ROOT || path.join(__dirname, '../../../third_party/arknights-live'));
const fixtures = path.join(ref, 'scripts/fixtures/records');
const dist = path.resolve(__dirname, '../dist/lifecycle-check.cjs');
function replay(tracker, name, clock) {
  const text = fs.readFileSync(path.join(fixtures, 'fixture-v3_1_1-' + name + '.jsonl'), 'utf8');
  let count = 0;
  for (const line of text.split(/\r?\n/).filter(Boolean)) {
    const rec = JSON.parse(line);
    if (rec.type !== 'frame' || !rec.data) continue;
    const frame = { t: Number(rec.t) || 0, dir: rec.dir, msg: Number(rec.msg), data: Buffer.from(rec.data, 'base64') };
    tracker.pushBattleFrames([frame], [], clock + count++);
  }
  return tracker.snapshot();
}
test('co-op result, early exit and solo on one live tracker', () => {
  esbuild.buildSync({
    entryPoints: [path.resolve(__dirname, '../src/core.ts')], outfile: dist, bundle: true,
    platform: 'node', target: 'node20', format: 'cjs', alias: { '@ref': path.join(ref, 'src') },
  });
  const { SessionTracker } = require(dist);
  const tracker = new SessionTracker({ dataRoot: ref });
  let t = 1_000_000;
  for (const [name, round, phase] of [['multi-full', 15, 'result'], ['single-early-stop', 2, 'prep'], ['single-full', 15, 'result']]) {
    const last = replay(tracker, name, t);
    assert.equal(last.health.lastError, '');
    assert.equal(last.round, round, name);
    assert.equal(last.phase, phase, name);
    assert.equal(last.lifecyclePhase, phase === 'result' ? 'ending' : 'playing', name);
    t += 60_000;
    tracker.pump(t);
    const empty = tracker.snapshot();
    assert.equal(empty.lifecyclePhase, 'waiting');
    assert.equal(empty.lastFrameAtEpochMs, null);
    assert.ok(!empty.round);
    assert.deepEqual(empty.shop, []);
    assert.deepEqual(empty.bench, []);
    assert.deepEqual(empty.board, []);
    assert.equal(empty.gold, null);
    t += 1_000;
  }
});
