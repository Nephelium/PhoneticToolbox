import base64
import io
import json
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageDraw
from PyQt6.QtGui import QGuiApplication

from ptb_desktop.papers import PaperService
from ptb_desktop.paper_vision import corners, pixel_frame
from ptb_desktop.vision_assistant import Assistant, PaperError, encoded


@pytest.mark.parametrize('rotation', [0, 90])
def test_native_pdf_region_has_correct_position_scale_and_rounding(tmp_path, rotation):
    from PyQt6.QtCore import QMarginsF, QSizeF
    from PyQt6.QtGui import QColor, QPageSize, QPainter, QPdfWriter

    app = QGuiApplication.instance() or QGuiApplication([])
    lib = tmp_path / 'lib'
    lib.mkdir()
    writer = QPdfWriter(str(lib / 'vector.pdf'))
    writer.setPageSize(QPageSize(QSizeF(100, 100), QPageSize.Unit.Point))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0))
    writer.setResolution(72)
    painter = QPainter(writer)
    painter.fillRect(0, 0, 100, 100, QColor('white'))
    painter.fillRect(20, 30, 20, 25, QColor('red'))
    painter.fillRect(60, 30, 20, 25, QColor('blue'))
    painter.end()
    del writer
    if rotation:
        from pypdf import PdfReader, PdfWriter
        with PdfReader(lib / 'vector.pdf') as source, PdfWriter() as output:
            output.add_page(source.pages[0].rotate(rotation))
            output.write(lib / 'rotated.pdf')
    service = PaperService(tmp_path / 'papers')
    try:
        documents = service.set_library_root(lib)['documents']
        doc = next(d['id'] for d in documents if d['title'] == ('rotated' if rotation else 'vector'))
        full = service.render(doc, 'original', 1, 400)
        region = [.4,.15,.75,.45] if rotation else [.15,.25,.45,.6]
        detail = service.render(doc, 'original', 1, 2400, region=region)
        with Image.open(io.BytesIO(base64.b64decode(detail['image'].split(',')[1]))) as im:
            assert max(im.size) in range(2399, 2403)
            assert im.getpixel((im.width//2, im.height//2))[:3] == (255, 0, 0)
            assert im.getpixel((2, 2))[:3] == (255, 255, 255)
            assert not ((np.asarray(im)[:, :, :3] == (0, 0, 255)).all(axis=2)).any()
        assert detail['imageWidth'] > full['imageWidth']*.3*10
        assert max(abs(x-y) for x,y in zip(detail['region'], region)) < .001
        # Region renders cannot poison the ordinary full-page cache.
        assert service.render(doc, 'original', 1, 400) == full
        with pytest.raises(PaperError):
            service.render(doc, 'original', 1, 2400, region=[.5, 0, .4, 1])
    finally:
        service.close_documents()


@pytest.mark.parametrize('fraction',[.2,.5,.85])
def test_native_pdf_clip_maps_known_vector_axis_without_page_position_drift(tmp_path,fraction):
    from PyQt6.QtCore import QMarginsF,QSizeF
    from PyQt6.QtGui import QColor,QPageSize,QPainter,QPdfWriter

    app=QGuiApplication.instance() or QGuiApplication([])
    lib=tmp_path/'lib';lib.mkdir()
    writer=QPdfWriter(str(lib/'axis.pdf'))
    writer.setPageSize(QPageSize(QSizeF(600,800),QPageSize.Unit.Point))
    writer.setPageMargins(QMarginsF(0,0,0,0));writer.setResolution(72)
    painter=QPainter(writer);painter.fillRect(0,0,600,800,QColor('white'))
    y=round(800*fraction);painter.drawLine(60,y,540,y);painter.end();del writer
    service=PaperService(tmp_path/'papers')
    try:
        doc=service.set_library_root(lib)['documents'][0]['id']
        detail=service.render(doc,'original',1,1000,region=[.15,fraction-.05,.85,fraction+.05])
        with Image.open(io.BytesIO(base64.b64decode(detail['image'].split(',')[1]))) as image:
            a=np.asarray(image.convert('L'))
        darkness=(255-a[:,50:-50]).mean(axis=1)
        ids=np.flatnonzero(darkness>10)
        observed=float(np.average(ids+.5,weights=darkness[ids]))
        top,bottom=detail['region'][1],detail['region'][3]
        expected=(y/800-top)/(bottom-top)*a.shape[0]
        assert abs(observed-expected)<.5
    finally:
        service.close_documents()


def fixture_service(tmp_path, frame=True):
    service = Assistant(tmp_path)
    service.cfg['url'] = 'http://localhost/vision'
    regions = []
    im = Image.new('RGB', (600, 800), 'white')
    if frame:
        draw = ImageDraw.Draw(im)
        for x in range(130,470,15): draw.rectangle((x,210,x+8,590),fill='#888888')
        draw.rectangle((120,200,480,600),outline='black',width=1)
    image = encoded(im)

    def page(request):
        if request == 'digest':
            return 'a'*64
        if isinstance(request, dict):
            # Deliberately return a slightly different, pixel-rounded region.
            region = [round(x, 3) for x in request['region']]
            regions.append(region)
            return dict(image=image, region=region)
        return dict(image=image)

    return service, page, regions


def test_transparent_pdf_background_matches_white_reader_sheet_before_api(tmp_path):
    im = Image.new('RGBA',(800,1000),(0,0,0,0))
    im.putpixel((10,10),(0,0,0,255))
    raw = io.BytesIO(); im.save(raw,'PNG')
    url = 'data:image/png;base64,'+base64.b64encode(raw.getvalue()).decode()
    service = Assistant(tmp_path)
    service.cfg['url'] = 'http://localhost/vision'

    def response(cfg,prompt,pictures):
        with Image.open(io.BytesIO(base64.b64decode(pictures[0].split(',')[1]))) as picture:
            assert picture.mode == 'RGB'
            assert picture.getpixel((0,0)) == (255,255,255)
            assert picture.getpixel((10,10)) == (0,0,0)
        return '{"candidate":false}'

    with patch('ptb_desktop.vision_assistant.image_request',response):
        assert service.run('scan',{'page':1},lambda spec:'a'*64 if spec=='digest' else dict(image=url)) == []


COARSE = dict(outer=[.2,.25,.7,.65], inner=[.25,.3,.65,.6],
              duration=99, low=999, high=9999, axis='log', evidence='coarse guess')
POINTS = [[.2,.25],[.8,.25],[.8,.75],[.2,.75]]
FINE = dict(corners=POINTS, duration=.3, low=0, high=5000, axis='linear', evidence='0–300 ms; 0–5 kHz',
            corner_checks=[True,True,True,True])


def test_complete_coarse_parameters_still_get_enlargement_independent_check_and_usage(tmp_path):
    service, page, regions = fixture_service(tmp_path)
    final = dict(FINE, confirmed=True, corners=[[.21,.26],[.79,.26],[.79,.74],[.21,.74]], high=4000)
    answers = iter([dict(candidate=True), dict(figures=[COARSE]), FINE, final])
    requests = []

    def reply(request, timeout):
        body = json.loads(request.data)
        requests.append(body['messages'][-1]['content'])
        return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content=json.dumps(next(answers))))],
            usage=dict(prompt_tokens=100, completion_tokens=20, prompt_cache_hit_tokens=30))).encode())

    with patch('ptb_desktop.vision_assistant.build_opener') as opener:
        opener.return_value.open.side_effect = reply
        result = service.run('scanPage', {'page':1}, page)
        assert 'error' not in result
        row, = result['value']
        assert row['review']['status'] == 'verified'
        assert row['duration'] == .3 and row['low'] == 0 and row['high'] == 4000 and row['axis'] == 'linear'
        assert len(regions) == 5 and len(requests) == 4
        assert len(requests[-1]) == 7  # Prompt, original/overlay and four corner views.
        assert requests[-1][1] != requests[-1][2]
        x,y,r,b = regions[0]
        assert row['corners'][0] == pytest.approx([x+120.5/600*(r-x), y+200.5/800*(b-y)])
        assert row['corners'][2] == pytest.approx([x+480.5/600*(r-x), y+600.5/800*(b-y)])
        assert row['review']['corner_checks'] == [True]*4
        assert [v['corner'] for v in row['review']['corner_views']] == ['TL','TR','BR','BL']
        assert row['review']['pixel_frame']['status'] == 'verified'
        assert result['cumulative']['input'] == 400 and result['cumulative']['output'] == 80
        assert result['cumulative']['calls'] == 4 and result['cumulative']['cached'] == 120
        reopened = Assistant(tmp_path)
        assert reopened.run('list', {}, page) == [row]
        assert service.run('scanPage', {'page':1}, page)['value'] == [row]
        assert opener.return_value.open.call_count == 4


@pytest.mark.parametrize('answer', [
    {'confirmed':False, 'evidence':'四角无法确认'},
    {'confirmed':True, **FINE, 'corners':[[.2,.2],[.8,.8],[.8,.2],[.2,.8]]},
    {'confirmed':True, **FINE, 'corners':[[0,.2],[.8,.2],[.8,.8],[0,.8]]},
    {'confirmed':True, **FINE, 'corners':[[.9,.1],[.97,.1],[.97,.3],[.9,.3]]},
    {'confirmed':True, **FINE, 'corner_checks':[True,True,False,True]},
    {'confirmed':True, **FINE, 'corner_checks':[True,True,True]},
    'invalid JSON',
])
def test_failed_check_keeps_proposal_blocks_reconstruction_until_manual_review(tmp_path, answer):
    service, page, regions = fixture_service(tmp_path)
    answers = iter([{'candidate':True}, {'figures':[COARSE]}, FINE, answer])
    with patch('ptb_desktop.vision_assistant.image_request', side_effect=lambda *args: (
            value if isinstance(value := next(answers), str) else json.dumps(value))):
        row, = service.run('scan', {'page':1}, page)
    assert row['review']['status'] == 'needs_review' and row['review']['reason']
    assert row['corners'] and row['duration'] == .3
    with pytest.raises(PaperError, match='四角尚待核对'):
        service.run('generate', dict(row, review={'status':'verified'}), page)
    # Merely editing a number must not claim the four corners were checked.
    row = service.run('editFigure', dict(row, duration=.4), page)
    assert row['review']['status'] == 'needs_review'
    confirmed = service.run('confirmFigure', {'uid':row['uid']}, page)
    assert confirmed['review']['status'] == 'manual'


def test_one_bad_figure_does_not_drop_other_figures_and_missing_scales_stay_null(tmp_path):
    service, page, regions = fixture_service(tmp_path)
    other = dict(COARSE, outer=[.2,.72,.7,.98], inner=[.25,.76,.65,.94])
    fine = dict(FINE, low=None)
    answers = iter([{'candidate':True}, {'figures':[COARSE, other]}, {}, fine, dict(fine, confirmed=True)])
    with patch('ptb_desktop.vision_assistant.image_request', side_effect=lambda *args: json.dumps(next(answers))):
        rows = service.run('scan', {'page':1}, page)
    assert len(rows) == 2 and rows[0]['review']['status'] == 'needs_review'
    assert rows[0]['duration'] is None  # Coarse numerical guesses cannot escape on failure.
    assert rows[1]['review']['status'] == 'verified' and rows[1]['low'] is None
    row = rows[0]
    changed = service.run('editFigure', dict(row, corners=[[.3,.3],[.6,.3],[.6,.6],[.3,.6]]), page)
    assert changed['review']['status'] == 'manual'


def test_prediction_extracts_high_resolution_region_and_keeps_page_coordinates(tmp_path):
    service = Assistant(tmp_path)
    digest = 'a'*64
    folder = tmp_path / 'papers' / digest
    folder.mkdir(parents=True)
    points = [[.2,.3],[.4,.3],[.4,.55],[.2,.55]]
    row = dict(uid='checked', page=1, inner=[.2,.3,.4,.55], outer=[.15,.25,.45,.6],
               corners=points, api_candidate=[.2,.3,.4,.55], review={'status':'verified'},
               duration=.3, low=0, high=5000, axis='linear')
    (folder / 'figures.json').write_text(json.dumps([row]), encoding='utf8')
    requests = []

    def page(request):
        if request == 'digest':
            return digest
        requests.append(request)
        assert request == dict(width=2400, region=row['inner'])
        return dict(image=encoded(Image.new('L', (1920,2400), 76)), region=row['inner'])

    def predict(image, params):
        assert image.shape == (800, 640, 3)  # The existing 1200×800 reconstruction budget.
        assert tuple(image[image.shape[0]//2, image.shape[1]//2]) == (76, 76, 76)
        return {'win_length_ms':20, 'dynamic_range_db':60}

    # Load the real reconstruction dependency before installing the prediction
    # spy, so its module-level import cannot leak the spy into later audio tests.
    import ptb_worker.paper_reconstruction
    with patch('ptb_worker.m09_parameters.predict', predict):
        assert service.run('predictFigure', row, page)['win_length_ms'] == 20
    assert len(requests) == 1
    saved, = service.run('list', {}, page)
    assert saved['corners'] == points and saved['inner'] == row['inner']


def test_pixel_frame_uses_solid_axes_and_ignores_pitch_and_dotted_segmentation():
    image = Image.new('RGB',(600,400),'white')
    draw = ImageDraw.Draw(image)
    for x in range(70,530,9): draw.rectangle((x,90,x+5,310),fill='#888888')
    draw.rectangle((60,80,540,320),outline='black',width=1)
    draw.line((100,120,520,280),fill='blue',width=3)
    for y in range(80,320,8):
        draw.line((180,y,180,y+2),fill='black')
    corrected, proof = pixel_frame(image,[[.11,.15],[.89,.15],[.89,.74],[.11,.74]])
    assert proof['status'] == 'verified'
    assert corrected == [[60.5/600,80.5/400],[540.5/600,80.5/400],[540.5/600,320.5/400],[60.5/600,320.5/400]]
    assert min(proof['line_support']) >= .86


def test_pixel_frame_excludes_shared_annotation_tier_and_handles_double_zero_line():
    image = Image.new('RGB',(600,500),'white')
    draw = ImageDraw.Draw(image)
    for x in range(70,530,9): draw.rectangle((x,90,x+5,310),fill='#888888')
    draw.rectangle((60,80,540,320),outline='black')
    draw.line((60,316,540,316),fill='black')
    draw.rectangle((60,320,540,380),outline='black')
    draw.line((54,320,546,320),fill='black')  # The labelled tick, outside the plotting frame.
    draw.text((180,340),'word labels',fill='black')
    corrected,proof = pixel_frame(image,[[.1,.15],[.9,.15],[.9,.78],[.1,.78]])
    assert proof['status']=='verified'
    assert corrected[2][1]==320.5/500
    assert corrected[3][1]==320.5/500
    assert proof['axes']['bottom']['tick_excess']>.08


def test_adjacent_zero_candidates_without_external_tick_evidence_stay_pending():
    image=Image.new('RGB',(600,500),'white');draw=ImageDraw.Draw(image)
    for x in range(70,530,9):draw.rectangle((x,90,x+5,310),fill='#888888')
    draw.rectangle((60,80,540,320),outline='black')
    draw.line((60,316,540,316),fill='black')
    original = [[.1,.15],[.9,.15],[.9,.78],[.1,.78]]
    returned,proof=pixel_frame(image,original)
    assert proof['status']=='unavailable'
    assert '刻度短线证据不足' in proof['reason']
    assert returned == original


def test_axis_centres_guards_narrow_vertical_bounds_without_nan():
    from ptb_desktop.paper_vision import axis_centres
    rgb = np.full((120, 120, 3), 255, dtype=np.int16)
    rgb[:, 50] = 0
    rgb[:, 53] = 0
    ink = (rgb.max(axis=2) < 220)
    aligned, info = axis_centres(rgb, ink, (50, 10, 53, 100))
    assert aligned is None
    assert info['status'] == 'unavailable'


@pytest.mark.parametrize('kind',['none','two_edges','slanted'])
def test_pixel_frame_refuses_incomplete_or_slanted_evidence(kind):
    image = Image.new('RGB',(600,400),'white')
    draw = ImageDraw.Draw(image)
    if kind == 'two_edges':
        draw.line((60,80,540,80),fill='black')
        draw.line((60,320,540,320),fill='black')
    points = [[.1,.2],[.9,.2],[.9,.8],[.1,.8]]
    if kind == 'slanted': points[1][1] = .3
    _, proof = pixel_frame(image,points)
    assert proof['status'] == 'unavailable'


def test_model_confirmation_without_independent_pixel_frame_stays_pending(tmp_path):
    service,page,_ = fixture_service(tmp_path,frame=False)
    answers = iter([{'candidate':True},{'figures':[COARSE]},FINE,dict(FINE,confirmed=True)])
    with patch('ptb_desktop.vision_assistant.image_request',side_effect=lambda *args:json.dumps(next(answers))):
        row, = service.run('scan',{'page':1},page)
    assert row['review']['status'] == 'needs_review'
    assert row['review']['pixel_frame']['status'] == 'unavailable'


def test_local_axis_alignment_preserves_parameters_audio_and_can_be_undone_without_api(tmp_path):
    service,_,_=fixture_service(tmp_path)
    def page(spec):
        if spec=='digest':return 'a'*64
        area=spec['region'];x0,y0,x1,y1=area
        image=Image.new('RGB',(600,800),'white');draw=ImageDraw.Draw(image)
        left,top=round((.245-x0)/(x1-x0)*600),round((.295-y0)/(y1-y0)*800)
        right,bottom=round((.655-x0)/(x1-x0)*600),round((.605-y0)/(y1-y0)*800)
        for x in range(left+10,right-10,15):draw.rectangle((x,top+10,x+8,bottom-10),fill='#888888')
        draw.rectangle((left,top,right,bottom),outline='black')
        return dict(image=encoded(image),region=area)
    folder=tmp_path/'papers'/('a'*64);folder.mkdir(parents=True)
    row=dict(uid='local',page=1,inner=[.25,.3,.65,.6],corners=[[.25,.3],[.65,.3],[.65,.6],[.25,.6]],
             outer=[.2,.25,.7,.65],duration=.3,low=0,high=5000,axis='linear',
             geometry_mode='manual',prediction={'win_length_ms':20},wav='b'*64+'.wav')
    path=folder/'figures.json';path.write_text(json.dumps([row]),encoding='utf8')
    (folder/row['wav']).write_bytes(b'keep original audio')
    with patch('ptb_desktop.vision_assistant.image_request',side_effect=AssertionError('Local alignment called API')):
        request={'uid':'local','page':999}
        aligned=service.run('alignFigure',request,page)
        assert request['page']==1
        assert aligned['inner']!=row['inner']
        assert aligned['review']['status']=='needs_review' and aligned['dirty']
        assert aligned['review']['pixel_frame']['axes']['definition']=='axis_line_centres'
        assert all(aligned[k]==row[k] for k in ('duration','low','high','axis','wav'))
        assert 'prediction' not in aligned
        with pytest.raises(PaperError,match='已更改'):
            service.run('play',{'uid':'local'},page)
        audio=service.run('play',{'uid':'local','previous':True},page)
        assert base64.b64decode(audio.split(',',1)[1])==b'keep original audio'
        saved=service.run('paperState',{},page)['figures'][0]
        assert saved['dirty'] and saved['review']['status']=='needs_review'
        restored=service.run('undoAlignFigure',{'uid':'local'},page)
        assert restored['inner']==row['inner'] and restored['corners']==row['corners']
        assert restored['geometry_mode']=='manual' and 'alignment_before' not in restored
        assert restored['dirty'] and restored['review']['status']=='manual'
        assert (folder/row['wav']).read_bytes()==b'keep original audio'
        assert service.run('paperState',{},page)['usage']['calls']==0


def test_failed_local_axis_alignment_does_not_change_existing_figure(tmp_path):
    service,page,_=fixture_service(tmp_path,frame=False)
    folder=tmp_path/'papers'/('a'*64);folder.mkdir(parents=True)
    row=dict(uid='local',page=1,inner=[.25,.3,.65,.6],duration=.3,low=0,high=5000,axis='linear')
    path=folder/'figures.json';path.write_text(json.dumps([row]),encoding='utf8')
    before=path.read_bytes()
    with pytest.raises(PaperError):service.run('alignFigure',{'uid':'local'},page)
    assert path.read_bytes()==before


@pytest.mark.parametrize('points', [None, [[True,.2]]*4,
    [[float('nan'),.2],[.8,.2],[.8,.8],[.2,.8]],
    [[.8,.2],[.8,.8],[.2,.8],[.2,.2]],
    [[.2,.2],[.2,.8],[.8,.8],[.8,.2]]])
def test_rejects_invalid_or_misordered_corners(points):
    with pytest.raises(PaperError):
        corners(points)
