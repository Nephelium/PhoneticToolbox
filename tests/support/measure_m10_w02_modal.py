"""Measure and audition /a i u/ with fixed F0, pressure and perturbation."""
import argparse
import wave
from pathlib import Path

import numpy as np
import parselmouth

from phonetic_core.vocal_tract.engine import Engine
from phonetic_core.vocal_tract.source_models import DEFAULT_SHAPE


def vowels(engine, source, hz):
    parts = []
    for vowel in 'aiu':
        tube = engine.prepare_tube(engine.preset(vowel))
        glottis = engine.glottis(hz, source=source)
        engine.reset_tube(tube, glottis)
        y = np.concatenate([engine.block_tube(tube, glottis, 480) for _ in range(70)])
        sound = parselmouth.Sound(y, sampling_frequency=engine.sr)
        pitch = sound.to_pitch(time_step=.01, pitch_floor=70, pitch_ceiling=600).selected_array['frequency']
        formants = sound.to_formant_burg(time_step=.01, maximum_formant=5500)
        f12 = [np.nanmedian([formants.get_value_at_time(i,t) for t in np.arange(.2,.50,.01)]) for i in (1,2)]
        segment = y[round(.2*engine.sr):round(.5*engine.sr)]
        spec = np.abs(np.fft.rfft(segment*np.hanning(len(segment))))
        bin_f0 = round(hz*len(segment)/engine.sr)
        h12 = 20*np.log10(spec[bin_f0]/spec[2*bin_f0])
        print(vowel, 'F0 F1 F2 H1-H2', *(round(x,2) for x in (np.median(pitch[pitch>0]),*f12,h12)))
        y[:480] *= np.linspace(0,1,480)
        y[-480:] *= np.linspace(1,0,480)
        parts.extend([y,np.zeros(round(.13*engine.sr))])
    return np.concatenate(parts[:-1])


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,help='Write user-requested A/B audition WAVs')
    args=parser.parse_args()
    for speaker in ('JD2','W02'):
        e=Engine(speaker,resource_dir=Path('resources/vocal_tract/native').resolve())
        try:
            e.configure_perturbation({'jitter':0,'shimmer':0,'seed':1},restart=True)
            # Each speaker's own modal shape, at its default pitch and at 200 Hz.
            samples={}
            for hz in sorted({round(e.default_f0),200}):
                label=f'{DEFAULT_SHAPE}-{hz}Hz'
                print(speaker,label)
                samples[label]=vowels(e,e.source_presets[DEFAULT_SHAPE],hz)
            if speaker=='W02' and args.output:
                args.output.mkdir(parents=True,exist_ok=True)
                gain=.85/max(np.abs(x).max() for x in samples.values())
                for label,x in samples.items():
                    with wave.open(str(args.output/f'W02-{label}.wav'),'wb') as out:
                        out.setparams((1,2,e.sr,0,'NONE','not compressed'))
                        out.writeframes(np.rint(x*gain*32767).astype('<i2').tobytes())
        finally:
            e.close()
