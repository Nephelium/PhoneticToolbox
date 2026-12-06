import { build } from 'vite';
import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const frontend = fileURLToPath(new URL('../', import.meta.url));
const config = join(frontend, '.voxfigura-source.local');
const source = process.argv[2] || process.env.PTB_VOXFIGURA_ROOT ||
  (existsSync(config) ? readFileSync(config, 'utf8').trim() : '');
const output = join(frontend, 'public', 'ipa-reference-media');
if (source) {
  const root = resolve(source);
  mkdirSync(output, { recursive: true });
  // Bundle the same sagittal renderer used by VoxFigura's IPA playback.
  const entry = join(root, 'src/vendor/m27-tract-studio/tract-renderer.js').replaceAll('\\', '/');
  const renderer = await build({
    configFile: false, root, publicDir: false, logLevel: 'error',
    plugins: [{
      name: 'ipa-tract-exports',
      resolveId(id) { if (id === 'ipa-tract-exports' || id.replaceAll('\\', '/').endsWith('/ipa-tract-exports')) return '\0ipa-tract-exports'; },
      load(id) { if (id === '\0ipa-tract-exports') return `export {interpM27AnimState,renderM27TractSvg} from ${JSON.stringify(entry)};`; },
    }],
    build: {write: false, lib: {entry: 'ipa-tract-exports', formats: ['es'], fileName: 'tract'}},
  });
  const chunks = (Array.isArray(renderer) ? renderer : [renderer]).flatMap(result => result.output);
  if (chunks.length !== 1 || chunks[0].type !== 'chunk') throw new Error('The offline IPA renderer must be self-contained');
  const envPython = join(frontend, '..', '.venv', 'm14', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  execFileSync(process.env.PTB_IPA_PYTHON || (existsSync(envPython) ? envPython : 'python'),
    ['-B', '-X', 'utf8', join(frontend, 'scripts/sync_ipa_references.py'), root, output], { input: chunks[0].code, stdio: ['pipe', 'inherit', 'inherit'] });
  const bytes = readFileSync(join(output, 'index.json'));
  const pin = JSON.stringify({ schema: JSON.parse(bytes).schema, sha256: createHash('sha256').update(bytes).digest('hex'), revision: JSON.parse(bytes).revision }, null, 2) + '\n';
  const lock = join(frontend, '../contracts/ipa-reference-snapshot.json');
  if (!existsSync(lock) || readFileSync(lock, 'utf8') !== pin) writeFileSync(lock, pin);
  if (process.argv[2]) writeFileSync(config, root + '\n');
} else if (!existsSync(join(output, 'index.json'))) {
  console.warn('IPA media snapshot missing. Run npm run ipa:sync -- <VoxFigura directory> to include offline reference recordings.');
}
