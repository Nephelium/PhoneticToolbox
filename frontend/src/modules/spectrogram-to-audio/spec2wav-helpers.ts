import {tr} from '../../i18n/index.ts';
import {localized} from '../module-localization.ts';
import type {ReconstructionConfig,ResearchContext} from '../../platform/research.ts';

export type VocoderStatus = Awaited<ReturnType<NonNullable<NonNullable<ResearchContext['files']['tasks']>['vocoderStatus']>>>;

export const SPEC2WAV_DEFAULTS: ReconstructionConfig = {
 mode:'image',
 invert_image:false,
 vocoder:'none',
 algorithm:'griffin_lim',
 reconstruction_profile:'legacy',
 inference_device:'auto',
 phase_initialization:'auto',
 frequency_axis:'linear',
 auto_parameters:false,
 channel:0,
 audio_fft:1024,
 dynamic_range:60,
 strokes:[],
 time_start:0,
 time_end:1,
 freq_start:0,
 freq_end:11025,
 min_db:-30,
 max_db:0,
 win_length_ms:10,
 n_iter:32,
 target_sr:0,
 seed:0,
 corners:null,
};

export const COMPONENT_STAGES: Record<string,string> = localized(()=>({
 idle:tr('modules.spectrogram-to-audio.not_downloaded'),
 downloading:tr('modules.spectrogram-to-audio.downloading'),
 verifying:tr('modules.spectrogram-to-audio.verifying'),
 extracting:tr('modules.spectrogram-to-audio.installing'),
 checking:tr('modules.spectrogram-to-audio.check_components'),
 complete:tr('modules.spectrogram-to-audio.downloaded_and_ready'),
 failed:tr('modules.spectrogram-to-audio.download_incomplete_retry_available'),
}));

export const JOB_STATES: Record<string,string> = localized(()=>({
 queued:tr('modules.spectrogram-to-audio.queued'),
 running:tr('modules.spectrogram-to-audio.reconstructing'),
 cancel_requested:tr('modules.spectrogram-to-audio.cancelling'),
 cancelled:tr('modules.spectrogram-to-audio.cancelled'),
 failed:tr('modules.spectrogram-to-audio.failed'),
 interrupted:tr('modules.spectrogram-to-audio.interrupted_retry_available'),
 succeeded:tr('modules.spectrogram-to-audio.completed'),
}));

export function formatDownloadPlanMessage(
 vocoder: VocoderStatus | undefined,
 completeCascade: boolean,
 neural: boolean,
 pipelineReady: boolean | undefined,
): string {
 const plan=(completeCascade?vocoder?.cascade_download_plan:undefined)??vocoder?.download_plan;
 if(!plan)return tr('modules.spectrogram-to-audio.shared_runtime_first_download');
 if((neural?pipelineReady:vocoder?.ready)&&vocoder?.runtime_ready!==false){
  return tr('modules.spectrogram-to-audio.shared_runtime_ready',{name:vocoder?.runtime_name||'PyTorch'});
 }
 return plan.runtime_required
  ? tr('modules.spectrogram-to-audio.shared_runtime_download_plan',{
   runtime:(plan.runtime_download_bytes/1e6).toFixed(1),
   model:(plan.model_download_bytes/1e6).toFixed(1),
   total:(plan.total_download_bytes/1e6).toFixed(1),
   space:(plan.required_free_bytes/1e9).toFixed(2),
  })
  : tr('modules.spectrogram-to-audio.shared_runtime_model_only',{
   model:(plan.model_download_bytes/1e6).toFixed(1),
  });
}

 export function predictionHintText(predicting:boolean,busy:boolean,calibrationReady:boolean,hasSource:boolean):string {
 if(predicting)return tr('modules.spectrogram-to-audio.predicting_parameters');
 if(busy)return tr('modules.spectrogram-to-audio.processing_current_spectrum_or_result');
 if(!calibrationReady)return tr('modules.spectrogram-to-audio.enter_a_duration_within_0_30_seconds_and_a');
 if(!hasSource)return tr('modules.spectrogram-to-audio.select_a_spectrogram_image_first');
 return '';
}

export function isValidCalibration(dur:number|string,f0:number|string,f1:number|string,axis:string):boolean {
 const d=Number(dur),s=Number(f0),e=Number(f1);
 return String(dur).trim()!==''&&String(f0).trim()!==''&&String(f1).trim()!==''&&Number.isFinite(d)&&d>0&&d<=30&&Number.isFinite(s)&&Number.isFinite(e)&&s>=0&&s<e&&e>=1&&e<=48000&&(axis!=='log'||s>0);
}

export function predictionPreviewConfig(p:{duration:number|string;freqStart:number|string;freqEnd:number|string;frequencyAxis:'linear'|'log';invertImage:boolean;corners:{x:number;y:number}[]}):ReconstructionConfig {
 return {
  ...SPEC2WAV_DEFAULTS,
  mode:'image',
  invert_image:p.invertImage,
  frequency_axis:p.frequencyAxis,
  auto_parameters:true,
  strokes:[],
  time_start:0,
  time_end:Number(p.duration),
  freq_start:Number(p.freqStart),
  freq_end:Number(p.freqEnd),
  corners:p.corners.length===4?p.corners.map(point=>({...point})):null,
 };
}

export function canvasPreviewConfig(p:{mode:'image'|'image_draw'|'audio_draw';invertImage:boolean;corners:{x:number;y:number}[];channel:number;audioFft:512|1024|2048}):ReconstructionConfig {
 if(p.mode==='audio_draw'){
  return {...SPEC2WAV_DEFAULTS,mode:'audio_draw',channel:p.channel,audio_fft:p.audioFft,dynamic_range:60,strokes:[],corners:null};
 }
 return {
  ...SPEC2WAV_DEFAULTS,
  mode:p.mode,
  invert_image:p.invertImage,
  auto_parameters:false,
  strokes:[],
  corners:p.corners.length===4?p.corners.map(point=>({...point})):null,
 };
}

 export function applySpec2WavAlgorithm(
 config:ReconstructionConfig,
 value:NonNullable<ReconstructionConfig['algorithm']>,
 prevGl:{iterations:number;phase:NonNullable<ReconstructionConfig['phase_initialization']>}
){
 const previous=config.algorithm;
 if(value==='amplitude_pipeline'&&previous==='griffin_lim'){prevGl.iterations=config.n_iter;prevGl.phase=config.phase_initialization??'auto';}
 config.algorithm=value;config.vocoder='none';config.inference_device='auto';
 if(value==='amplitude_pipeline'){config.n_iter=64;config.phase_initialization='pulse';}
 else if(previous==='amplitude_pipeline'){config.n_iter=prevGl.iterations;config.phase_initialization=prevGl.phase;}
}

export function canSubmitSpec2Wav(p:{usesVocoder:boolean;vocoder?:VocoderStatus;completeCascade:boolean;mode:string;config:ReconstructionConfig;calibrationReady:boolean;hasSource:boolean;hasReconstruct:boolean;busy:boolean;predicting:boolean;checkingPython:boolean;editorReady:boolean;neural:boolean;pipelineReady?:boolean}):boolean {
 const c=p.config,a=p.mode==='audio_draw';
 const validManual=typeof c.min_db==='number'&&typeof c.max_db==='number'&&Number.isFinite(c.min_db)&&Number.isFinite(c.max_db)&&c.min_db>=-160&&c.max_db<=20&&c.min_db<c.max_db&&typeof c.win_length_ms==='number'&&Number.isFinite(c.win_length_ms)&&c.win_length_ms>0&&c.win_length_ms<=160&&Number.isInteger(c.n_iter)&&c.n_iter>=1&&c.n_iter<=256&&Number.isInteger(c.seed)&&c.seed>=0&&c.seed<=4294967295;
 return (!p.usesVocoder||p.vocoder?.runtime_ready!==false)&&(!p.completeCascade||a||(c.freq_end<=8000&&c.time_end-c.time_start>=.05))&&(a||p.calibrationReady)&&p.hasSource&&p.hasReconstruct&&!p.busy&&!p.predicting&&!p.checkingPython&&(a||validManual)&&(p.mode==='image'||p.editorReady)&&(a||!p.neural||p.pipelineReady===true)&&(a||c.vocoder!=='bigvgan'||p.vocoder?.ready===true)&&(a||c.inference_device!=='cuda'||p.vocoder?.gpu_ready===true);
}

export function formatComponentMessage(
 filesKind: ResearchContext['files']['kind'],
 vocoder: VocoderStatus | undefined,
 completeCascade: boolean,
 neural: boolean,
 pipelineReady: boolean | undefined,
 pipelineAvailable: boolean | undefined,
): string {
 if(filesKind==='server')return tr('modules.spectrogram-to-audio.the_web_app_uses_server_side_griffin_lim_reconstruction');
 if(completeCascade&&vocoder&&!vocoder.cascade_ready&&!vocoder.cascade_available){
  return tr('modules.spectrogram-to-audio.complete_cascade_not_published');
 }
 if(neural&&vocoder&&!pipelineReady&&!pipelineAvailable){
  return tr('modules.spectrogram-to-audio.spectral_restoration_and_vocoder_downloads_are_not_yet_released');
 }
 if(vocoder?.ready&&(!neural||pipelineReady)){
  return tr('modules.spectrogram-to-audio.downloaded_available_offline');
 }
 const p=vocoder?.progress;
 if(p&&p.stage!=='idle'){
  return `${COMPONENT_STAGES[p.stage]??tr('modules.spectrogram-to-audio.processing')}${p.total>0?' · '+Math.floor(p.completed/p.total*100)+'%':''}`;
 }
 if(vocoder?.available){
  const bytes=completeCascade
   ?(vocoder.cascade_download_plan?.total_download_bytes??vocoder.download_bytes)
   :neural
    ?(vocoder.pipeline_download_bytes??vocoder.download_bytes)
    :vocoder.download_bytes;
  return tr('modules.spectrogram-to-audio.not_downloaded_approximately_value_mb',{v0:(bytes/1e6).toFixed(1)});
 }
 return vocoder
  ? tr('modules.spectrogram-to-audio.component_download_not_yet_released')
  : tr('modules.spectrogram-to-audio.checking_component_status');
}
