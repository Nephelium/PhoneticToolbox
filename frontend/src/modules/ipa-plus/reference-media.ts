export interface ReferenceRecording {
  id: string; title: string; audio: string; visual: string;
  sampleRate: number; channels: number;
}
export interface ReferenceIndex {
  schema: number; renderer?: string; records: ReferenceRecording[]; symbols: Record<string, number[]>;
}
export interface ReferenceVisual {
  wave: [number, number][]; duration: number; spectrogram: string; maximumHz: number;
  phones: {start_s:number;end_s:number;label:string}[]; tract?: TractAnimation;
}
export interface TractAnimation {
  frames: {t:number;pts:number[]}[]; fps:number; parts:string[]; part_sizes:number[];
}
export interface TractRenderer {
  interpM27AnimState(animation:TractAnimation, time:number): unknown;
  renderM27TractSvg(svg:SVGSVGElement, animation:TractAnimation, frame:unknown, options:object): void;
}
const base = () => new URL(import.meta.env.BASE_URL + 'ipa-reference-media/', document.baseURI);
export function referenceAsset(name: string) {
  if (!/^[0-9a-f]{64}\.(wav|mp3|png|webp|json|mjs)$/.test(name)) throw new Error('Invalid IPA asset');
  return new URL(name, base()).href;
}
let pending: Promise<ReferenceIndex> | undefined;
export function referenceIndex() {
  pending ??= fetch(new URL('index.json',base())).then(async response => {
    if (!response.ok) throw new Error(String(response.status));
    const index = await response.json() as ReferenceIndex;
    if (![2,3].includes(index.schema) || (index.schema === 3 && !/^[0-9a-f]{64}\.mjs$/.test(index.renderer ?? '')) || !Array.isArray(index.records) || !index.symbols) throw new Error('Invalid IPA reference index');
    return index;
  }).catch(error => { pending = undefined; throw error; });
  return pending;
}
