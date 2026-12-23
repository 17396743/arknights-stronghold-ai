// Bundle the real CLI against a fake recorder. This test never starts a native capturer.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { spawn } = require('node:child_process');
const { createInterface } = require('node:readline');
const esbuild = require('esbuild');

const mocks = {
  './core': 'export const CAPTURE_PORTS_SPEC="test"; export class SessionTracker { pump(){} consumeDirty(){return false} snapshot(){return {type:"snapshot"}} }',
  '@ref/live/pcapng-tail': 'export class PcapngTail {readNew(){return []}}',
  '@ref/live/capture': [
    'import fs from "node:fs"; import path from "node:path";',
    'export class LiveCapture {',
    ' constructor(opts){this.dir=opts.dir; this.scenario=opts.ifName; this.pcapFile=path.join(this.dir,"battle.pcapng")}',
    ' start(){fs.writeFileSync(this.pcapFile, "synthetic"); fs.writeFileSync(path.join(this.dir,"readme.txt"),"keep")}',
    ' async waitRunning(){if(this.scenario==="error")throw new Error("mock failed")}',
    ' status(){return {status:this.scenario==="lost"?"error":"running"}}',
    ' async stop(){fs.appendFileSync(path.join(this.dir,"calls.txt"),"s");',
    '   await new Promise(r=>setTimeout(r,20));',
    '   return {status:this.scenario==="busy"?"running":"stopped"}}',
    '}',
  ].join('\n'),
};

test('only a closed session discards its own temporary capture', {timeout: 20000}, async t => {
  const tmp = fs.realpathSync(require('node:os').tmpdir());
  const root = fs.mkdtempSync(path.join(tmp, 'stronghold-test-'));
  t.after(() => {
    assert.equal(path.dirname(fs.realpathSync(root)), tmp);
    assert.match(path.basename(root), /^stronghold-test-[A-Za-z0-9]{6}$/);
    fs.rmSync(root, {recursive: true});
  });
  const bundle = path.join(root, 'mock.cjs');
  await esbuild.build({
    entryPoints: [path.resolve(__dirname, '../src/index.ts')], outfile: bundle,
    bundle: true, platform: 'node', target: 'node20', format: 'cjs',
    plugins: [{name: 'offline-only', setup(build) {
      build.onResolve({filter: /^(@ref\/|\.\/core$)/}, args => {
        if (!Object.hasOwn(mocks, args.path)) throw new Error(args.path);
        return {path: args.path, namespace: 'fake'};
      });
      build.onLoad({filter: /.*/, namespace: 'fake'}, args => ({contents: mocks[args.path]}));
    }}],
  });
  for (const scenario of ['normal', 'error', 'lost', 'busy', 'eof']) {
    const dir = path.join(root, scenario);
    fs.mkdirSync(dir);
    const existing = path.join(dir, 'battle.pcapng');
    fs.writeFileSync(existing, 'outside');
    const child = spawn(process.execPath, [bundle], {windowsHide:true, stdio:['pipe','pipe','pipe']});
    const events = [];
    let warnings = '';
    child.stderr.on('data', bytes => {warnings += String(bytes)});
    const closed = new Promise((resolve, reject) => {
      child.once('error', reject);
      child.once('close', resolve);
    });
    const deadline = setTimeout(() => child.kill(), 6000);
    const send = obj => child.stdin.write(JSON.stringify(obj) + '\n');
    createInterface({input: child.stdout}).on('line', line => {
      const event = JSON.parse(line);
      events.push(event);
      if (event.type === 'hello') {
        send({cmd:'start', options:{dir, iface:scenario, capturerPath:bundle}});
      } else if (event.status === 'running' && scenario !== 'lost') {
        if (scenario !== 'eof') send({cmd:'quit'});
        child.stdin.end();  // quit and EOF can arrive before the first stop finishes.
      } else if (event.type === 'error' && event.context === 'start') {
        send({cmd:'quit'});
      }
    });
    const code = await closed;
    clearTimeout(deadline);
    assert.equal(code, 0, scenario + ' ' + warnings);
    assert.equal(fs.readFileSync(existing, 'utf8'), 'outside');
    const session = fs.readdirSync(dir).filter(name => name.startsWith('s_'));
    assert.equal(session.length, 1);
    const here = path.join(dir, session[0]);
    assert.equal(fs.existsSync(path.join(here, 'battle.pcapng')), scenario === 'busy', scenario);
    assert.equal(fs.readFileSync(path.join(here, 'calls.txt'), 'utf8'), 's');
    assert.equal(fs.readFileSync(path.join(here, 'readme.txt'), 'utf8'), 'keep');
    assert.equal(events.some(e=>e.context === 'start'), scenario === 'error');
    assert.equal(events.some(e=>e.context === 'capture'), scenario === 'lost');
    assert.equal(warnings.includes('temporary file retained'), scenario === 'busy');
  }
});
