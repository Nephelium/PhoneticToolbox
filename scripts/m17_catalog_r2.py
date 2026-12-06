"""M17 R2: explicit terminology, source locators and reviewed matrix placement.

No source document is shipped or read at product runtime. Entry identities and
insertion sequences are preserved; charts are a view over the original inventory.
"""
from __future__ import annotations

# Independently transcribed from the user-supplied Chinese chart (2007,
# revised to 2005). User correction on 2026-10-03 takes precedence: click = 啧音.
# These names take precedence over the 2008 handbook prose.
DIACRITIC_NAMES = {
 '̥':'清化','̬':'浊化','ʰ':'送气','̹':'更圆','̜':'略展','̟':'偏前','̠':'偏后',
 '̈':'央化','̽':'中-央化','̩':'成音节','̯':'不成音节','˞':'r音色',
 '̤':'气声性','̰':'嘎裂声性','̼':'舌唇','ʷ':'唇化','ʲ':'腭化','ˠ':'软腭化',
 'ˤ':'咽化','̴':'软腭化或咽化','̝':'偏高','̞':'偏低','̘':'舌根偏前',
 '̙':'舌根偏后','̪':'齿化','̺':'舌尖性','̻':'舌叶性','̃':'鼻化',
 'ⁿ':'鼻除阻','ˡ':'边除阻','̚':'无闻除阻','̊':'清化（上置异体）',
}
SUPRA_NAMES = {'ˈ':'主重音','ˌ':'次重音','ː':'长','ˑ':'半长','̆':'超短',
 '|':'小(音步)组块','‖':'大(语调)组块','.':'音节间隔','‿':'连接(间隔不出现)'}
OTHER_NAMES = {'ʍ':'唇-软腭清擦音','w':'唇-软腭浊近音','ɥ':'唇-硬腭浊近音',
 'ʜ':'会厌清颤音（会厌清擦音）','ʢ':'会厌浊颤音（会厌浊擦音）','ʡ':'会厌爆发音','ɕ':'龈-腭清擦音',
 'ʑ':'龈-腭浊擦音','ɺ':'龈边浊闪音','ɧ':'同时发ʃ和x'}
PLACE_NAMES = [('齿／齿龈','齿/龈'),('齿龈','龈'),('声门','喉'),('龈腭','龈-腭')]
MANNER_NAMES = [('闪音／拍音','拍音或闪音'),('挤喉','喷'),('吸气音','啧音'),('塞音','爆发音')]

def rename(e, name):
 old=e['nameZh']
 if old!=name: e['aliases']=sorted(set(e['aliases']+[old]));e['nameZh']=name

def ref(e, source, locator):
 item={'sourceId':source,'locator':locator}
 if item not in e['sourceRefs']:e['sourceRefs'].append(item)

def _sync_prose_terms(text):
 for old,new in [
  ('齿／齿龈','齿/龈'),
  ('闪音／拍音','拍音或闪音'),
  ('挤喉音','喷音'),
  ('挤喉记号','喷音记号'),
  ('挤喉号','喷音号'),
  ('挤喉','喷'),
  ('吸气音','啧音'),
  ('塞音','爆发音'),
  ('声门爆发音','喉爆发音'),
  ('清声门擦音','清喉擦音'),
  ('浊声门擦音','浊喉擦音'),
  ('龈腭','龈-腭'),
  ('齿龈爆发音','龈爆发音'),
  ('齿龈鼻音','龈鼻音'),
  ('齿龈颤音','龈颤音'),
  ('齿龈拍音或闪音','龈拍音或闪音'),
  ('齿龈闪音','龈闪音'),
  ('齿龈擦音','龈擦音'),
  ('齿龈边擦音','龈边擦音'),
  ('齿龈近音','龈近音'),
  ('齿龈边近音','龈边近音'),
  ('齿龈边闪音','龈边闪音'),
  ('齿龈塞擦音','龈塞擦音'),
  ('齿龈边塞擦音','龈边塞擦音'),
  ('齿龈内爆音','龈内爆音'),
  ('齿龈喷','龈喷'),
  ('齿龈边啧音','龈边啧音'),
 ]:
  text=text.replace(old,new)
 return text

def apply_r2(entries, charts):
 before=[(e['id'],e['insertText']) for e in entries]
 for e in entries:
  if e['system']!='ipa':continue
  s=e['section'];name=e['nameZh'];v=e['insertText']
  if s in ('pulmonic','nonpulmonic','combinations'):
   for old,new in PLACE_NAMES+MANNER_NAMES:name=name.replace(old,new)
   if s=='combinations' and name.endswith('闪音') and not name.endswith('拍音或闪音') and not name.endswith('边闪音'):
    name=name[:-2]+'拍音或闪音'
  if s=='other' and v in OTHER_NAMES:
   if v=='ʜ': e['aliases']=sorted(set(e['aliases']+['会厌清擦音','会厌清颤音']))
   if v=='ʢ': e['aliases']=sorted(set(e['aliases']+['会厌浊擦音','会厌浊颤音']))
   name=OTHER_NAMES[v]
  if s=='nonpulmonic':
   if v=='ǃ':name='龈(后)啧音'
   if v=='ʼ':name='喷音记号'
  if s in ('diacritics','suprasegmentals'):
   mapping=DIACRITIC_NAMES if s=='diacritics' else SUPRA_NAMES
   if not e['isExample'] and v in mapping:name=mapping[v]
   elif e['isExample']:
    # Link examples to their immediately preceding independent mark, never
    # infer their semantic name from a substring inside the insertion value.
    previous=next(x for x in reversed(entries[:entries.index(e)]) if x['system']=='ipa' and x['section']==s and not x['isExample'])
    name=previous['nameZh']+'（示例）'
  if s=='tones':name=name.replace('特高','超高').replace('特低','超低')
  if s=='vowels':
   for old,new in [('次高','次闭'),('半高','半闭'),('次低','次开'),('半低','半开'),('高','闭'),('低','开')]:name=name.replace(old,new)
  rename(e,name)
  # Restrict terminology edits in prose to IPA entries. Anatomical descriptions
  # may still say 声门 or 齿龈: these name organs rather than chart headings.
  if s in ('pulmonic','nonpulmonic','combinations'):
   for key in ('descriptionZh','contrastZh'):
    e[key]=_sync_prose_terms(e[key])
  ref(e,'ipa-chart-zh-2007','2007中文版（修订至2005年）／'+({'pulmonic':'辅音(肺部气流)','nonpulmonic':'辅音(非肺部气流)','vowels':'元音','other':'其他符号','diacritics':'附加符号','suprasegmentals':'超音段','tones':'声调与词重调','combinations':'构音术语与附加符号组合'}[s]))
  loc={'pulmonic':'第2.4节，pp.9–12（PDF pp.28–31）','nonpulmonic':'第2.5节，pp.12–13（PDF pp.31–32）','vowels':'第2.6节，pp.13–17（PDF pp.32–36）','other':'第2.9节，pp.23–24（PDF pp.42–43）','diacritics':'第2.8节，pp.20–23（PDF pp.39–42）','suprasegmentals':'第2.7节，pp.17–20（PDF pp.36–39）','tones':'第2.7节，pp.18–20（PDF pp.37–39）','combinations':'第2.4、2.8–2.9节，p.12、pp.20–24（PDF p.31、pp.39–43）'}[s]
  ref(e,'ipa-handbook-jiang-2008',loc)
  if s=='pulmonic' and v in ('t','d','n','r','ɾ','ɹ','l','ɬ','ɮ'):
   e['descriptionZh']+='中文版中除擦音外的齿、龈、龈后三栏共用相应基本符号；本扩展矩阵以龈栏为导航锚点，具体部位可用附加符号细化。' if v not in ('ɬ','ɮ') else ''
  if s=='pulmonic' and v in ('h','ɦ','ʔ'):
   e['contrastZh']='15×13 扩展矩阵将喉部构音（Laryngeal Articulations）分为喉（开）、喉（闭）与上喉（咽）三栏：h 与 ɦ 位于声门开放的喉（开）栏，ʔ 位于声门完全闭合的喉（闭）栏，因此 ʔ 无清浊对立。'
  if s=='other' and v=='ʜ':
   e['descriptionZh']='在会厌／杓会厌区域形成的清音。官方 IPA 原表（2005/2026）将其列于“其他符号”作为会厌清擦音；现代喉镜与声学研究表明其典型实现伴随杓状会厌襞颤动，本 15×13 扩展矩阵据此置于颤音行。'
   e['contrastZh']='核对纸本官方 IPA 表时须注意两套口径：官方原表归入“其他符号”（会厌清擦音），与上喉（咽）清擦音 ħ 邻近；现代咽喉构音研究常依其颤动生理特征归入颤音，与无颤动的 ħ 区分。'
  if s=='other' and v=='ʢ':
   e['descriptionZh']='在会厌／杓会厌区域形成的浊音。官方 IPA 原表（2005/2026）将其列于“其他符号”作为会厌浊擦音；现代喉镜与声学研究表明其典型实现伴随杓状会厌襞颤动，本 15×13 扩展矩阵据此置于颤音行。'
   e['contrastZh']='核对纸本官方 IPA 表时须注意两套口径：官方原表归入“其他符号”（会厌浊擦音），现代咽喉构音研究常依其颤动特征归入颤音，与无颤动的 ʕ 及单次拍动的 ʢ̆ 区分。'
  if s=='other' and v=='ʡ':
   e['contrastZh']='在 15×13 扩展矩阵中，ʡ 归于上喉（咽）Epilaryngeal (Pharyngeal) 栏的爆发音行，与喉（闭）栏的声门爆发音 ʔ 相区分；此栏同时涵盖咽壁/舌根构音（ħ ʕ）与会厌/杓会厌构音（ʜ ʢ ʡ）。'
  if s=='other' and v=='ʍ':
   e['contrastZh']='官方 IPA 表将 ʍ 列于“其他符号”并命名为唇-软腭清擦音；许多扩展辅音表（包括本 15×13 矩阵）将其置于近音行，与浊唇-软腭近音 w 及唇-硬腭近音 ɥ 对照显示。'
  if s=='other' and v=='ɧ':
   e['contrastZh']='本 15×13 扩展矩阵将其置于软腭擦音下排以便查找；它仍表示同时发后龈 ʃ 与软腭 x 的双重构音，具体舌形与实现因语言而异。'
  if s=='nonpulmonic' and v in 'ʘǀǃǂǁ':
   ref(e,'ipa-chart-zh-2007','中文名称：啧音，按中文版图表及校正图核对')
  if s=='nonpulmonic' and v in 'ʘǀǃǂǁ':
   e['contrastZh']='啧音采用舌气流机制，前后闭塞间腔体扩大后释放前部闭塞；与肺部吸气言语区分。ǃ是音标字母，不能以普通感叹号替换。'
   if v=='ǂ':
    e['descriptionZh']+='本 15×13 扩展矩阵依图面体例将该腭龈/硬腭前部啧音置于硬腭栏。'
   if v=='ǃ':
    e['descriptionZh']+='本 15×13 扩展矩阵依图面体例将其与齿龈边啧音 ǁ 同置于龈栏。'
  if s=='nonpulmonic' and v in 'ɓɗʄɠʛ':e['contrastZh']='内爆音与喉部上升形成的喷音相区别；也不同于肺部吸气言语。'
  if s=='diacritics' and not e['isExample']:
   if v=='̚':e['contrastZh']='无闻除阻指未听到独立的爆破释放。闭塞可以经鼻腔、舌侧或后续音段解除，不能据此判定从未除阻。'
   if v=='˞':e['contrastZh']='r音色描述听觉性质。舌尖后卷和团舌等不同舌形都可能产生相关音色，不能从此符号唯一反推出舌形。'
   if v in ('̝','̞'):e['contrastZh']='偏高、偏低可改变元音舌位，也可改变辅音的狭窄程度；ɹ̝可用于更强摩擦的实现，β̞可用于近音实现。'
  if s=='vowels':
   for old,new in [('次高','次闭'),('次低','次开'),('高前','闭前'),('高央','闭央'),('高后','闭后'),('半高','半闭'),('半低','半开'),('低前','开前'),('低后','开后')]:
    e['descriptionZh']=e['descriptionZh'].replace(old,new)
  if s=='tones':
   e['descriptionZh']=e['descriptionZh'].replace('特高','超高').replace('特低','超低')
 # Repair an earlier dentolabial organ inversion using the clinical chart and
 # the Chinese 2013 paper: upper lip against lower teeth.
 for e in entries:
  if e['system']=='extipa' and e['section']=='articulatory' and e['insertText'] in ('͆','p͆','b͆'):
   ref(e,'extipa-ball-2018','p.156，第2.1节：dentolabial与labiodental的部位方向；PDF p.2')
   e['descriptionZh']='上唇与下齿接触或接近的齿唇构音，区别于下唇与上齿形成的唇齿构音。附加号须与具体基底一起解释。'
  if e['system']=='extipa' and any(x in e['nameEn'] for x in ('partially denasal','fricative nasal escape','velopharyngeal friction')):
   ref(e,'extipa-ball-2024','p.692 三项修订及p.693 Figure 2（PDF pp.2–3）；2024批准，现行2025表沿用')
 # Precise locations and independently authored explanations. Fixed Chinese
 # VoQS names are deliberately untouched.
 book_sections={'labial':'第1.5.4节，pp.26–28','lingual':'第1.5.2节，pp.20–24','velum':'第1.5.1节，pp.19–20','jaw':'第1.5.3节，pp.24–26','larynx':'第1.4.2节，pp.15–19'}
 phonation_pages={'V':'第2.3.3节，pp.44–47','F':'第2.3.10节，pp.60–63','W':'第2.3.7节，pp.53–56','C':'第2.3.11节，pp.63–67','V̤':'第2.3.8节，pp.56–58','Ṿ':'第2.3.9节，pp.58–60','V̰':'第2.3.11节，pp.63–67','V!':'第2.3.12节，pp.67–71','V‼':'第2.3.13节，pp.71–73','Ṿ‼':'第2.3.9、2.3.13节，pp.58–60、71–73','V𐞀':'第2.3.14节，pp.73–75','V͉':'第2.4节，pp.78–79','V͈':'第2.4节，pp.78–79'}
 descriptions={
 'V':'以声带周期振动为主要声源的参照发声设置。常态指未突出标记其他发声性质，并不规定某个固定基频，也不保证它是每个语言群体最常见的音质。',
 'F':'通常由声带纵向拉长、振动边缘变薄的设置形成，常位于较高音区。判断时结合发声机制与听觉性质，单独一个高F0值不足以确定假声。',
 'W':'气流经收窄的喉上管道产生耳语噪声，缺少常规声带周期振动。与加上声带振动的耳语声 Ṿ 区分。',
 'V̤':'声带振动伴随漏气，喉上管道相对开放。与耳语声 Ṿ 相比，喉部收缩较弱；两者都可有噪声，不能仅以是否带气流声分类。',
 'Ṿ':'在耳语设置中加入声带振动，通常伴杓会厌区域收缩和喉上管道变窄。单下点与气声 V̤ 的双下点分开；具体喉位和收缩程度可变化。',
 'C':'以嘎裂脉冲为显著特征的发声类型，常见低频或不规则振动。与常态浊声中呈现嘎裂性质的 V̰ 区别使用，不以统一基频阈值划分。',
 'V̰':'常态浊声带嘎裂性质，常伴较低或不规则的声带脉冲。嘎裂可有不同的喉部振动实现，不等同于所有粗糙音质。',
 'V!':'带粗糙听觉性质的发声。喉构音模型将其与喉部收缩、振动不规则及噪声联系；叹号不代表高响度，也不唯一指明室襞振动。',
 'V‼':'室襞参与持续振动的发声，可与下方声带振动并存。与一般糙声区分，若需确定振动来源，应结合喉部观察而非仅凭听感。',
 'V̬‼':'用于复音，即可感知两个同时音高成分的音质。不同振动源或振动模式可能产生类似表现，符号本身不确定具体病因，也不等同于一般粗糙。',
 'V𐞀':'杓会厌襞受气流驱动而振动，作为声源参与发声。上标小型大写AA标记这一来源，与室襞声源区别。实际振动可与声带声源相互作用。',
 'V͉':'相对参照较松弛的喉部发声设置，借用弱构音附加号表示。它不直接等于较轻响度或固定的低肌张力测量值。',
 'V͈':'相对参照较紧或受压的发声设置（pressed phonation / 紧声），借用强构音附加号表示。此处的“挤喉发声”指声门内收与喉部收缩引起的紧声，不同于非肺部外向气流机制的喷音（挤喉音）。具体收缩部位须结合观察说明，不能仅由符号唯一确定。',
 'Ṽ':'一段言语中较持续的鼻腔耦合设置，影响多个音段的共鸣。程度与腭咽通道的开放程度及持续时间有关，不能按单个元音鼻化直接概括整段音质。',
 'V͊':'一段言语中本来具有鼻音性的部分减弱或失去鼻音性的设置。它与extIPA用于单音的部分去鼻化分属不同描述层级，具体范围须用转写说明。',
 'Vꟸ':'咽门及相关咽腔较扩张的整体设置，可伴舌体前移和喉位降低。它描述共鸣通道设置，不等同于单纯低音高；上标带横H保留指定Unicode形式。',
 }
 for e in entries:
  if e['system']!='voqs':continue
  sec=e['section'];v=e['insertText']
  if v in descriptions:e['descriptionZh']=descriptions[v]
  # Every revised item has both chart evidence and prose location.
  loc={'airstream':'pp.166、168，第2.1、3.1节；p.169 Figure 2','phonation':'pp.166、168–170，第2.2、3.2节；p.169 Figure 2','larynx':'p.170 第3.3节；p.169 Figure 2','scope':'pp.168、170，第2.4、3.4节；p.169 Figure 2 底部例句'}.get(sec,'pp.166、168、170，第2.3、3.3节；p.169 Figure 2')
  e['sourceRefs'][0]['locator']=loc+'／'+e['nameEn']
  if v in phonation_pages:ref(e,'voice-quality-esling-2019',phonation_pages[v]+'；PDF页码为印刷页码加22')
  elif sec in book_sections:ref(e,'voice-quality-esling-2019',book_sections[sec]+'；PDF页码为印刷页码加22')
  elif sec=='phonation' and v not in ('ꟿ','И','V̬‼'):
   ref(e,'voice-quality-esling-2019','第1.4.1节，pp.13–15；第2章pp.53–75，组合发声的相互制约；PDF页码为印刷页码加22')
  if sec=='scope':e['contrastZh']='数字1–3是转写者对同一参照的相对程度判断，不是统一声压、基频、病理严重度或临床量表分数。多个标签可组合，生理上的兼容性须另行判断。'
 # Exact Figure 1 15x13 matrix placement with explicit sub-rows and alignment.
 columnGroups=[{'label':'口腔构音','span':12},{'label':'喉部构音','span':3}]
 columns=['双唇','唇齿','齿唇','舌唇','齿','龈','龈后','卷舌','龈-腭','硬腭','软腭','小舌','喉（开）','喉（闭）','上喉（咽）']
 labels=['爆发音','鼻音','颤音','拍音或闪音','擦音','边擦音','近音','边近音','塞擦音','边塞擦音','内爆音','喷音','啧音']
 rows=[{'label':name,'cells':[{'ids':[]} for _ in columns]} for name in labels]
 matrix={'id':'extended','title':'辅音','subtitle':'按 15 个构音部位与 13 种构音方式排列；口腔构音 12 列与喉部构音 3 列分区。含扩展字母及无连音线塞擦音与喷音组合；空格不表示构音不可能。','kind':'matrix','columnGroups':columnGroups,'columns':columns,'rows':rows,'ids':[]}
 old={s['id']:s for s in charts['ipa']}
 byid={e['id']:e for e in entries}
 by_text={}
 for key in ('pulmonic','nonpulmonic','other','combinations'):
  for ident in old[key]['ids']:
   by_text[byid[ident]['insertText']]=ident
 placed=set()
 def put_cell(row,col,items,*,subrows=None,align=None,split=False):
  cell=rows[row]['cells'][col]
  resolved=[by_text[s] for s in items]
  cell['ids']=resolved
  if subrows is not None:
   cell['rows']=[[by_text[s] if s else '' for s in sr] for sr in subrows]
  if align is not None:
   cell['align']=align
  if split:
   cell['split']=True
  for ident in resolved:
   if ident not in placed:
    matrix['ids'].append(ident)
    placed.add(ident)
 # Row 0: Plosive
 put_cell(0,0,['pʰ','p','b'])
 put_cell(0,1,['p̪','b̪'])
 put_cell(0,2,['p͆','b͆'])
 put_cell(0,3,['t̼','d̼'])
 put_cell(0,4,['t̪ʰ','t̪','d̪'])
 put_cell(0,5,['tʰ','t','d'])
 put_cell(0,6,['t̠ʰ','t̠','d̠'])
 put_cell(0,7,['ʈʰ','ʈ','ɖ'])
 put_cell(0,8,['ȶʰ','ȶ','ȡ'])
 put_cell(0,9,['cʰ','c','ɟ'])
 put_cell(0,10,['kʰ','k','ɡ'])
 put_cell(0,11,['qʰ','q','ɢ'])
 put_cell(0,13,['ʔ'],split=True)
 put_cell(0,14,['ʡ'],split=True)
 # Row 1: Nasal
 put_cell(1,0,['m̥','m'])
 put_cell(1,1,['ɱ̊','ɱ'])
 put_cell(1,2,['m̥͆','m͆'])
 put_cell(1,3,['n̼̊','n̼'])
 put_cell(1,4,['n̪̊','n̪'])
 put_cell(1,5,['n̊','n'])
 put_cell(1,6,['n̠̊','n̠'])
 put_cell(1,7,['ɳ̊','ɳ'])
 put_cell(1,8,['ȵ̊','ȵ'])
 put_cell(1,9,['ɲ̊','ɲ'])
 put_cell(1,10,['ŋ̊','ŋ'])
 put_cell(1,11,['ɴ̥','ɴ'])
 # Row 2: Trill
 put_cell(2,0,['ʙ̥','ʙ'])
 put_cell(2,3,['r̼̊','r̼'])
 put_cell(2,4,['r̪̊','r̪'])
 put_cell(2,5,['r̊','r'])
 put_cell(2,6,['r̠̊','r̠'])
 put_cell(2,11,['ʀ̥','ʀ'])
 put_cell(2,14,['ʜ','ʢ'])
 # Row 3: Tap or Flap
 put_cell(3,0,['ⱱ̟'],align='right')
 put_cell(3,1,['ⱱ'],align='right')
 put_cell(3,5,['ɾ̥','ɾ','ɺ'],subrows=[['ɾ̥','ɾ'],['','ɺ']])
 put_cell(3,7,['ɽ̊','ɽ'])
 put_cell(3,11,['ʀ̆'],align='right')
 put_cell(3,14,['ʢ̆'],align='right')
 # Row 4: Fricative
 put_cell(4,0,['ɸ','β'])
 put_cell(4,1,['f','v'])
 put_cell(4,2,['f͆','v͆'])
 put_cell(4,3,['θ̼','ð̼'],subrows=[['',''],['θ̼','ð̼']])
 put_cell(4,4,['s̪','z̪','θ','ð'],subrows=[['s̪','z̪'],['θ','ð']])
 put_cell(4,5,['s','z'])
 put_cell(4,6,['s̠','z̠','ʃ','ʒ'],subrows=[['s̠','z̠'],['ʃ','ʒ']])
 put_cell(4,7,['ʂ','ʐ'])
 put_cell(4,8,['ɕ','ʑ'])
 put_cell(4,9,['ç','ʝ'])
 put_cell(4,10,['x','ɣ','ɧ'],subrows=[['x','ɣ'],['ɧ','']])
 put_cell(4,11,['χ','ʁ'])
 put_cell(4,12,['h','ɦ'])
 put_cell(4,14,['ħ','ʕ'])
 # Row 5: Lateral fricative
 put_cell(5,3,['ɬ̼','ɮ̼'])
 put_cell(5,4,['ɬ̪','ɮ̪'])
 put_cell(5,5,['ɬ','ɮ'])
 put_cell(5,6,['ɬ̠','ɮ̠'])
 # Row 6: Approximant
 put_cell(6,0,['β̞','ʍ','ɥ','w'],subrows=[['','β̞'],['ʍ','ɥ','w']])
 put_cell(6,1,['ʋ'],align='right')
 put_cell(6,3,['ɹ̼'],align='right')
 put_cell(6,4,['ð̞'],align='right')
 put_cell(6,5,['ɹ̥','ɹ'])
 put_cell(6,7,['ɻ̊','ɻ'])
 put_cell(6,9,['ʝ̞','j','ɥ'],subrows=[['','ʝ̞'],['j','ɥ']])
 put_cell(6,10,['ɣ̞','ʍ','ɰ','w'],subrows=[['','ɣ̞'],['ʍ','ɰ','w']])
 put_cell(6,11,['ʁ̞'],align='right')
 put_cell(6,14,['ʕ̞'],align='right')
 # Row 7: Lateral approximant
 put_cell(7,3,['l̼'],align='right')
 put_cell(7,4,['l̪'],align='right')
 put_cell(7,5,['l'],align='right')
 put_cell(7,6,['l̠'],align='right')
 put_cell(7,7,['ɭ'],align='right')
 put_cell(7,9,['ʎ'],align='right')
 put_cell(7,10,['ʟ'],align='right')
 # Row 8: Affricate
 put_cell(8,0,['pɸ','bβ'])
 put_cell(8,1,['p̪f','b̪v'])
 put_cell(8,2,['p͆f͆','b͆v͆'])
 put_cell(8,3,['t̼θ̼','d̼ð̼'],subrows=[['',''],['t̼θ̼','d̼ð̼']])
 put_cell(8,4,['t̪s̪','d̪z̪','t̪θ','d̪ð'],subrows=[['t̪s̪','d̪z̪'],['t̪θ','d̪ð']])
 put_cell(8,5,['ts','dz'])
 put_cell(8,6,['t̠s̠','d̠z̠','tʃ','dʒ'],subrows=[['t̠s̠','d̠z̠'],['tʃ','dʒ']])
 put_cell(8,7,['ʈʂ','ɖʐ'])
 put_cell(8,8,['ȶɕ','ȡʑ'])
 put_cell(8,9,['cç','ɟʝ'])
 put_cell(8,10,['kx','ɡɣ'])
 put_cell(8,11,['qχ','ɢʁ'])
 put_cell(8,14,['ʡħ','ʡʕ'])
 # Row 9: Lateral affricate
 put_cell(9,5,['tɬ','dɮ'])
 # Row 10: Implosive
 put_cell(10,0,['ɓ̥','ɓ'])
 put_cell(10,5,['ɗ̥','ɗ'])
 put_cell(10,7,['ᶑ̥','ᶑ'])
 put_cell(10,9,['ʄ̥','ʄ'])
 put_cell(10,10,['ɠ̥','ɠ'])
 put_cell(10,11,['ʛ̥','ʛ'])
 # Row 11: Ejective
 put_cell(11,0,['pʼ'],align='left')
 put_cell(11,1,['fʼ'],align='left')
 put_cell(11,4,['θʼ','t̪θʼ'],subrows=[['θʼ'],['t̪θʼ']],align='left')
 put_cell(11,5,['tʼ','sʼ','rʼ','tsʼ','tɬʼ'],subrows=[['tʼ','sʼ','rʼ'],['tsʼ','tɬʼ']],align='left')
 put_cell(11,6,['ʃʼ','tʃʼ'],subrows=[['ʃʼ'],['tʃʼ']],align='left')
 put_cell(11,7,['ʈʼ','ʂʼ','ʈʂʼ'],subrows=[['ʈʼ','ʂʼ'],['ʈʂʼ']],align='left')
 put_cell(11,8,['ȶɕʼ'],align='left')
 put_cell(11,9,['cʼ','çʼ','cçʼ'],subrows=[['cʼ','çʼ'],['cçʼ']],align='left')
 put_cell(11,10,['kʼ','xʼ','kxʼ'],subrows=[['kʼ','xʼ'],['kxʼ']],align='left')
 put_cell(11,11,['qʼ','χʼ','qχʼ'],subrows=[['qʼ','χʼ'],['qχʼ']],align='left')
 # Row 12: Click
 put_cell(12,0,['ʘ'],align='left')
 put_cell(12,4,['ǀ'],align='left')
 put_cell(12,5,['ǃ','ǁ'],align='left')
 put_cell(12,9,['ǂ'],align='left')
 remaining=[ident for key in ('pulmonic','nonpulmonic','other','combinations') for ident in old[key]['ids'] if ident not in placed]
 extras={'id':'extras','title':'其他符号与连音线','subtitle':'独立挤喉记号与连音线。','kind':'list','ids':remaining}
 charts['ipa']=[matrix,old['vowels'],extras,old['diacritics'],old['suprasegmentals'],old['tones']]
 old['tones']['title']='声调与词重调'
 assert before==[(e['id'],e['insertText']) for e in entries]
 assert len(matrix['ids'])+len(remaining)==sum(len(old[k]['ids']) for k in ('pulmonic','nonpulmonic','other','combinations'))
