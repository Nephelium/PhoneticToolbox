"""P16 actual Windows REAPER/Python computations and result roundtrip, synthetic only."""
from pathlib import Path
import hashlib
import sys
import numpy as np
import pytest
from phonetic_core.models.audio import AudioInput
from phonetic_core.ports.acoustic import AcousticBackends
from phonetic_core.services.acoustic import analyze_audio
from ptb_api.acoustic_models import AcousticRequest,AcousticInputSnapshot,AcousticResult
from ptb_worker.acoustic_result import to_core_config,build_acoustic_result
from ptb_worker.io.scratch import Scratch
from ptb_worker.native.reaper import Reaper
from ptb_worker.reaper_policy import PolicyReaper


@pytest.mark.skipif(sys.platform!='win32',reason='This resource is the registered Windows REAPER binary')
@pytest.mark.parametrize('policy',['native_required','python_only','native_then_python'])
def test_actual_backends_produce_identified_roundtrippable_results(tmp_path,policy):
    root=Path(__file__).resolve().parents[2]
    # Rich periodic excitation: a pure sine is legitimately unvoiced for REAPER.
    time=np.arange(44100)/44100
    waveform=sum(np.sin(2*np.pi*180*k*time)/k for k in range(1,16))
    samples=(waveform/np.max(np.abs(waveform))*16000).astype(np.int16)
    digest=hashlib.sha256(samples.tobytes()).hexdigest()
    request=AcousticRequest(project_id='00000000-0000-4000-8000-000000000001',idempotency_key='review-science-01',
        inputs={'audio':{'asset_id':'00000000-0000-4000-8000-000000000002','sha256':digest}},
        config={'selection':{'keys':['pF0','rF0','pF1']},'backend_policy':{'reaper':policy}})
    audio=AudioInput(samples,44100)
    with Scratch(tmp_path,16_000_000) as scratch:
        native=lambda:Reaper(root/'resources/research/reaper.exe',scratch)
        backend=PolicyReaper(policy,native)
        result=analyze_audio(audio,to_core_config(request.config),backends=AcousticBackends(reaper=backend))
        inputs=[AcousticInputSnapshot(**request.inputs.audio.model_dump(),role='audio',expires_at=200.)]
        wire=build_acoustic_result(result,audio,request,inputs,native_sha256=backend.native_sha256)
    assert wire.metadata.computation_revision=='acoustic/4'
    assert wire.metadata.algorithm_version=='reviewed-numeric/2'
    assert AcousticResult.model_validate_json(wire.model_dump_json())==wire
    observed=next(item for item in wire.metadata.backends if item.stage=='reaper')
    assert observed.actual==('reaper_python' if policy=='python_only' else 'native_reaper')
    assert np.isfinite(result.f0_praat).any()
    assert np.isfinite(result.f0_reaper).any()


def test_old_metadata_without_revision_still_reads_as_legacy():
    from ptb_api.acoustic_models import AcousticMetadata
    assert AcousticMetadata.model_fields['computation_revision'].default=='acoustic/1'


def test_zero_spectral_window_with_measured_pitch_survives_exports(tmp_path):
    import sqlite3
    from contextlib import closing
    from openpyxl import load_workbook
    from ptb_worker.io.parameter_bundle import BundleWriter, export_xlsx

    fs = 16000
    times = np.arange(fs) / fs
    samples = .5 * np.sin(2*np.pi*400*times) + .15 * np.sin(2*np.pi*800*times)
    samples[7880:8120] = 0  # 15 ms gap covers five periods, inside a 40 ms energy window.
    keys = ['pF0', 'Intensity', 'H1_pF0', 'H1H2u_pF0', 'SpectralSlope_pF0']
    request = AcousticRequest(project_id='00000000-0000-4000-8000-000000000001', idempotency_key='zero-spectrum-test',
        inputs={'audio': {'asset_id': '00000000-0000-4000-8000-000000000002', 'sha256': hashlib.sha256(samples.tobytes()).hexdigest()}},
        config={'selection': {'keys': keys}, 'settings': {'energy_window_ms': 40., 'smooth_win_size': 3},
                'backend_policy': {'reaper': 'disabled'}})
    audio = AudioInput(samples, fs)
    result = analyze_audio(audio, to_core_config(request.config), selective=True)
    source = AcousticInputSnapshot(**request.inputs.audio.model_dump(), role='audio', expires_at=None)
    wire = build_acoustic_result(result, audio, request, [source])
    restored = AcousticResult.model_validate_json(wire.model_dump_json())
    historical = wire.model_dump(mode='json')
    historical['metadata'].update(computation_revision='acoustic/3', algorithm_version='reviewed-numeric/1')
    assert AcousticResult.model_validate(historical).metadata.algorithm_version == 'reviewed-numeric/1'
    center = restored.times_s.index(.5)
    columns = {c.key: c for c in restored.numeric}
    assert columns['pF0'].values[center] == pytest.approx(400., abs=1.)
    assert columns['Intensity'].values[center] is not None
    for key in keys[2:]:
        assert columns[key].values[center] is None and columns[key].nonfinite[center] == 1
        assert columns[key].values[center-1] is not None

    # Check the same numeric arrays through the table writer and Excel export.
    arrays = result.to_dataframe().to_dict('series')
    database, excel = tmp_path/'spectrum.sqlite', tmp_path/'spectrum.xlsx'
    writer = BundleWriter(database)
    writer.append('params', {key: series.to_numpy() for key, series in arrays.items()})
    writer.finish({})
    names = [columns[key].label for key in keys[2:]]
    with closing(sqlite3.connect(database)) as conn:
        quoted = ', '.join(f'"{name}"' for name in names)
        assert conn.execute(f'SELECT {quoted} FROM params WHERE Time_s=?', (.5,)).fetchone() == (None, None, None)
    export_xlsx(database, excel)
    book = load_workbook(excel)
    try:
        rows = book['params'].iter_rows(values_only=True, max_col=len(arrays))
        labels = next(rows)
        row = next(row for row in rows if row[labels.index('Time_s')] == .5)
        assert all(row[labels.index(name)] is None for name in names)
    finally:
        book.close()
