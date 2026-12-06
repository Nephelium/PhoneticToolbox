const speakers = new Set(['JD2', 'JD2-2D', 'W02', 'W02-2D']);
const kinds = new Set(['ipa', 'pinyin']);

function packPath(speaker, kind) {
  if (!speakers.has(speaker) || !kinds.has(kind)) throw new Error('Unknown factory library');
  return 'factory/' + speaker + '/' + kind + '.json';
}

export async function getBundledFactoryPack(speaker, kind) {
  const result = await fetch(new URL(packPath(speaker, kind), import.meta.url));
  if (!result.ok) throw new Error('Bundled factory library unavailable');
  const pack = await result.json();
  if (pack.speaker !== speaker || pack.format !== 'phonetic-toolbox-vocal-presets') throw new Error('Invalid factory library');
  return pack;
}

export async function getFactoryCatalog(speaker) {
  const [ipa, pinyin] = await Promise.all([...kinds].map(kind => getBundledFactoryPack(speaker, kind)));
  return {ipa, pinyin};
}

export async function downloadFactoryPack(speaker, kind) {
  packPath(speaker, kind);
  const {request} = await import('./platform.js');
  return request('factory/download', {speaker, kind});
}
