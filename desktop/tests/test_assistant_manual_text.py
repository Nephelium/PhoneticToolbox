import json
from unittest.mock import patch

from ptb_desktop import vision_assistant as assistant


def test_text_only_manual_section_supports_citations_and_navigation(tmp_path,monkeypatch):
    chapter=dict(body=dict(content=[dict(type='heading',attrs=dict(id='batch'),content=[dict(type='text',text='批量语谱图转音频')]),
        dict(type='paragraph',content=[dict(type='text',text='核对四角，填写参数，再批量合成。')])]))
    (tmp_path/'chapter.json').write_text(json.dumps(chapter),encoding='utf8')
    (tmp_path/'project.json').write_text(json.dumps(dict(assets=[],chapters=[dict(id='m18',moduleId='M18',title='论文精读',path='chapter.json')])),encoding='utf8')
    monkeypatch.setattr(assistant,'MANUAL',tmp_path)
    def model(cfg,prompt,pictures):
        assert pictures==[] and '核对四角' in prompt and 'm18#batch' in prompt
        assert '自然、易懂' in prompt and '不得写进 text' in prompt
        assert '友善、有耐心' in prompt and '避免生硬的命令口吻' in prompt
        return json.dumps(dict(claims=[dict(text='先核对四角。',sources=['m18#batch'])]))
    with patch.object(assistant,'image_request',side_effect=model):
        result=assistant.evidence(dict(url='http://localhost/test',scope='manual'),'M18','批量语谱图转音频')
    assert result['chapter']=='m18' and result['figure']=='batch'
    assert result['images']==[] and result['refs']==['m18#batch']
    assert result['answer']=='先核对四角。'
    assert result['blocks']==[dict(text='先核对四角。',images=[])]


def test_actual_batch_manual_reaches_assistant_with_the_new_method():
    def model(cfg,prompt,pictures):
        assert '批量语谱图转音频' in prompt and 'NAFNet' in prompt and 'BigVGAN' in prompt
        assert '四角' in prompt and '本地' in prompt
        assert 'm18#m18-batch-audio' in prompt
        return json.dumps(dict(claims=[dict(text='按手册核对四角后合成。',sources=['m18#m18-batch-audio'])]))
    with patch.object(assistant,'image_request',side_effect=model):
        result=assistant.evidence(dict(url='http://localhost/test',scope='manual'),'M18','介绍一下批量语谱图转音频的方法')
    assert result['chapter']=='m18' and result['figure']=='m18-batch-audio'
    assert '不足' not in result['answer']


def test_illustrated_manual_evidence_still_returns_the_cited_picture(tmp_path,monkeypatch):
    from PIL import Image
    Image.new('RGB',(40,30),'white').save(tmp_path/'figure.png')
    nodes=[dict(type='heading',attrs=dict(id='picture-section'),content=[dict(type='text',text='频谱窗口截图')]),
           dict(type='figure',attrs=dict(id='picture-anchor',assetId='picture'))]
    (tmp_path/'chapter.json').write_text(json.dumps(dict(body=dict(content=nodes))),encoding='utf8')
    asset=dict(id='picture',kind='image',path='figure.png',distribution='public',caption='频谱窗口')
    (tmp_path/'project.json').write_text(json.dumps(dict(assets=[asset],chapters=[dict(id='m18',moduleId='M18',title='论文精读',path='chapter.json')])),encoding='utf8')
    monkeypatch.setattr(assistant,'MANUAL',tmp_path)
    def model(cfg,prompt,pictures):
        assert len(pictures)==1 and 'picture' in prompt
        return json.dumps(dict(claims=[dict(text='查看频谱窗口。',sources=['picture'])]))
    with patch.object(assistant,'image_request',side_effect=model):
        result=assistant.evidence(dict(url='http://localhost/test',scope='manual'),'M18','频谱窗口截图')
    assert result['figure']=='picture-anchor' and len(result['images'])==1
    assert result['images'][0]['caption']=='频谱窗口'
    assert result['blocks']==[dict(text='查看频谱窗口。',images=result['images'])]


def test_legacy_evidence_sentence_and_source_tags_stay_out_of_explanation():
    text='先观察模型。依据：正文布局说明，手册配图可见模型区。〔生理参数合成、m10-overview-light-scaled-r20261007〕\n再拖动圆点调整。〔ŋ〕'
    cleaned=assistant.explanation_text(text,['生理参数合成','m10-overview-light-scaled-r20261007'])
    assert cleaned=='先观察模型。\n再拖动圆点调整。〔ŋ〕'
    assert assistant.explanation_text('依据：仅复述材料。',['m10#overview'])==''


def test_illustrations_follow_their_explanation_and_stay_optional(tmp_path,monkeypatch):
    from PIL import Image
    Image.new('RGB',(40,30),'white').save(tmp_path/'figure.png')
    nodes=[dict(type='heading',attrs=dict(id='overview'),content=[dict(type='text',text='声道模型布局')]),
           dict(type='paragraph',content=[dict(type='text',text='在模型上拖动圆点调整器官。')]),
           dict(type='figure',attrs=dict(id='figure-anchor',assetId='m10-overview-light-scaled-r20261007'))]
    asset=dict(id='m10-overview-light-scaled-r20261007',kind='image',path='figure.png',distribution='public')
    (tmp_path/'chapter.json').write_text(json.dumps(dict(body=dict(content=nodes))),encoding='utf8')
    (tmp_path/'project.json').write_text(json.dumps(dict(assets=[asset],chapters=[dict(id='m10',moduleId='M10',title='生理参数合成',path='chapter.json')])),encoding='utf8')
    monkeypatch.setattr(assistant,'MANUAL',tmp_path)
    claims=[dict(text='先看模型区。',sources=['m10#overview'],images=[]),
            dict(text='拖动下图中的圆点调整器官。',sources=[asset['id']],images=[asset['id']]),
            dict(text='调整后观察形状。',sources=[asset['id']],images=[asset['id']]),
            dict(text='无来源的操作。',sources=['unknown'],images=[asset['id']])]
    with patch.object(assistant,'image_request',return_value=json.dumps(dict(claims=claims))):
        result=assistant.evidence(dict(url='http://localhost/test',scope='manual'),'M10','声道模型布局')
    assert [block['text'] for block in result['blocks']]==[claim['text'] for claim in claims[:3]]
    assert [len(block['images']) for block in result['blocks']]==[0,1,0]
    assert result['images'][0]['caption']=='操作示意图'
    assert result['chapter']=='m10' and result['figure']=='figure-anchor'
    assert result['answer']=='先看模型区。\n\n拖动下图中的圆点调整器官。\n\n调整后观察形状。'
    assert asset['id'] not in result['answer'] and '〔' not in result['answer']
    claims[1]['images']=[]
    claims[2]['images']=[]
    with patch.object(assistant,'image_request',return_value=json.dumps(dict(claims=claims))):
        text_only=assistant.evidence(dict(url='http://localhost/test',scope='manual'),'M10','声道模型布局')
    assert text_only['images']==[] and all(not block['images'] for block in text_only['blocks'])


def test_unverified_picture_is_not_shown(tmp_path,monkeypatch):
    from PIL import Image
    Image.new('RGB',(40,30),'white').save(tmp_path/'figure.png')
    nodes=[dict(type='heading',attrs=dict(id='overview'),content=[dict(type='text',text='声道布局')]),
           dict(type='figure',attrs=dict(id='figure-anchor',assetId='picture'))]
    asset=dict(id='picture',kind='image',path='figure.png',distribution='public')
    (tmp_path/'chapter.json').write_text(json.dumps(dict(body=dict(content=nodes))),encoding='utf8')
    (tmp_path/'project.json').write_text(json.dumps(dict(assets=[asset],chapters=[dict(id='m10',moduleId='M10',title='生理参数合成',path='chapter.json')])),encoding='utf8')
    monkeypatch.setattr(assistant,'MANUAL',tmp_path)
    claims=[dict(text='先看模型区。',sources=['m10#overview'],images=['picture','https://example.invalid/image.png'])]
    with patch.object(assistant,'image_request',return_value=json.dumps(dict(claims=claims))):
        result=assistant.evidence(dict(url='http://localhost/test',scope='manual'),'M10','声道布局')
    assert result['answer']=='先看模型区。' and result['images']==[]
