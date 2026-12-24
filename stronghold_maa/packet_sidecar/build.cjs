const fs = require('node:fs');
const path = require('node:path');
const esbuild = require('esbuild');

const rootDir = __dirname;
const refRoot = path.resolve(process.env.STRONGHOLD_REF_ROOT || process.argv[2] || path.join(rootDir, '..', '..', 'third_party', 'arknights-live'));
const refSrc = path.join(refRoot, 'src');
if (!fs.existsSync(path.join(refSrc, 'engine', 'engine.ts'))) {
  console.error('找不到参考仓源码目录: ' + refSrc);
  process.exit(1);
}

const refPlugin = {
  name: 'stronghold-ref-src',
  setup(build) {
    build.onResolve({ filter: /^@ref\// }, (args) => {
      const rel = args.path.slice('@ref/'.length);
      const full = path.join(refSrc, rel + '.ts');
      if (!fs.existsSync(full)) return { errors: [{ text: '参考仓模块不存在: ' + full }] };
      return { path: full };
    });
  },
};

esbuild.build({
  entryPoints: [path.join(rootDir, 'src', 'index.ts')],
  outfile: path.join(rootDir, 'dist', 'sidecar.cjs'),
  bundle: true,
  platform: 'node',
  target: 'node20',
  format: 'cjs',
  plugins: [refPlugin],
  logLevel: 'info',
}).catch((err) => { console.error(err); process.exit(1); });
