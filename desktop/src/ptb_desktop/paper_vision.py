"""Enlarged PDF localization and a separate visual check, in local coordinates."""

import base64
import io
import json
import math

from PIL import Image, ImageDraw

from .papers import PaperError


def corners(values):
    if (not isinstance(values, list) or len(values) != 4
            or not all(isinstance(p, list) and len(p) == 2
                       and all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in p)
                       for p in values)):
        raise PaperError('局部四角坐标无效。')
    for i, a in enumerate(values):
        b, c = values[(i+1) % 4], values[(i+2) % 4]
        if (b[0]-a[0])*(c[1]-b[1]) - (b[1]-a[1])*(c[0]-b[0]) <= 1e-6:
            raise PaperError('局部四角必须按左上、右上、右下、左下组成凸四边形。')
    tl, tr, br, bl = values
    if tl[0]+bl[0] >= tr[0]+br[0] or tl[1]+tr[1] >= bl[1]+br[1]:
        raise PaperError('局部四角顺序无效。')
    # A corner at the cut edge may hide an incomplete plotting area.
    if any(v <= .002 or v >= .998 for p in values for v in p):
        raise PaperError('谱图区贴近局部裁图边缘，可能裁断，请人工核对。')
    return values


def bounds(points):
    xs, ys = zip(*points)
    return [min(xs), min(ys), max(xs), max(ys)]


def same_target(points, region, coarse):
    points = corners(points)
    rect = bounds(page_points(points, region))
    if min(rect[2], coarse[2]) <= max(rect[0], coarse[0]) or min(rect[3], coarse[3]) <= max(rect[1], coarse[1]):
        raise PaperError('局部结果偏离原候选，可能选中相邻子图，请人工核对。')
    return points


def local_points(points, region):
    x, y, r, b = region
    return [[(px-x)/(r-x), (py-y)/(b-y)] for px, py in points]


def page_points(points, region):
    x, y, r, b = region
    return [[x+px*(r-x), y+py*(b-y)] for px, py in points]


def parameters(result):
    data = {}
    for k in ('duration', 'low', 'high'):
        value = result.get(k)
        data[k] = value if type(value) in (float, int) and math.isfinite(value) else None
    data['axis'] = result.get('axis') if result.get('axis') in ('linear', 'log') else None
    return data


def axis_centres(rgb, ink, rect):
    """Locate axis stroke centres; use external ticks to resolve adjacent lines.

    Coordinates are continuous image coordinates: pixel i has centre i + .5.
    The spectrum's last dark row must not replace the labelled low-frequency axis.
    """
    import numpy as np

    height,width=ink.shape
    x0,y0,x1,y1=rect
    gray=rgb.mean(axis=2)

    def candidates(profile,shade,target,radius,limit):
        lo=max(0,math.floor(target-radius));hi=min(len(profile),math.ceil(target+radius)+1)
        indices=np.flatnonzero(profile[lo:hi]>=.86)+lo
        if not len(indices):return []
        groups=np.split(indices,np.flatnonzero(np.diff(indices)>1)+1)
        result=[]
        for group in groups:
            if group[-1]-group[0]+1>limit:continue
            weights=shade[group]
            centre=float(np.average(group+.5,weights=weights)) if weights.sum()>0 else float(group.mean()+.5)
            result.append(dict(centre=centre,start=int(group[0]),end=int(group[-1]),support=float(profile[group].max())))
        return result

    rows=slice(max(0,y0+2),min(height,y1-1))
    vertical=ink[rows].mean(axis=0);shade=(255-gray[rows]).mean(axis=0)
    sides=[]
    for target in (x0,x1):
        choices=candidates(vertical,shade,target,max(5,min(16,width*.006)),max(5,round(width*.004)))
        choices.sort(key=lambda item:abs(item['centre']-target))
        if not choices or (len(choices)>1 and abs(abs(choices[0]['centre']-target)-abs(choices[1]['centre']-target))<.75):
            return None,{'status':'unavailable','reason':'相邻纵边界无法明确区分，请人工核对。'}
        sides.append(choices[0])
    left,right=(item['centre'] for item in sides)
    start,end=max(0,math.ceil(left)+3),min(width,math.floor(right)-2)
    if start>=end:
        return None,{'status':'unavailable','reason':'纵边界间距过窄，无法确认横轴线，请人工核对。'}
    horizontal=ink[:,start:end].mean(axis=1);shade=(255-gray[:,start:end]).mean(axis=1)
    extent=max(8,min(18,round(width*.006)))
    outside=[]
    for a,b in ((max(0,math.floor(left)-extent),max(0,math.floor(left)-2)),
                (min(width,math.ceil(right)+2),min(width,math.ceil(right)+extent))):
        if b>a:outside.append(ink[:,a:b].mean(axis=1))
    horizontal_axes=[]
    for target in (y0,y1):
        choices=candidates(horizontal,shade,target,max(8,min(24,height*.035)),max(8,round(height*.015)))
        for item in choices:
            centre=round(item['centre']-.5)
            distance=max(4,item['end']-item['start']+3)
            nearby=[min(height-1,max(0,centre+offset)) for offset in (-distance-2,-distance-1,-distance,distance,distance+1,distance+2)]
            item['tick_excess']=max((float(profile[item['start']:item['end']+1].max()-np.median(profile[nearby])) for profile in outside),default=0.)
        if not choices:
            return None,{'status':'unavailable','reason':'未找到主频率轴端点的连续轴线。'}
        choices.sort(key=lambda item:(-item['tick_excess'],abs(item['centre']-target)))
        if len(choices)>1 and (choices[0]['tick_excess']<.08 or choices[0]['tick_excess']-choices[1]['tick_excess']<.035):
            return None,{'status':'unavailable','reason':'谱纹末端与刻度轴线相邻，刻度短线证据不足，请逐角核对。'}
        horizontal_axes.append(choices[0])
    top,bottom=(item['centre'] for item in horizontal_axes)
    if not left<right or not top<bottom:
        return None,{'status':'unavailable','reason':'坐标轴交点顺序无效。'}
    aligned=[[left/width,top/height],[right/width,top/height],
             [right/width,bottom/height],[left/width,bottom/height]]
    return aligned,dict(status='verified',definition='axis_line_centres',
                        left=sides[0],right=sides[1],top=horizontal_axes[0],bottom=horizontal_axes[1])


def pixel_frame(image, points):
    """Snap a nearly rectangular proposal only to four long, thin, neutral edges.

    No reliable frame leaves the proposal for manual review. Spectral energy,
    dotted segmentation and coloured pitch tracks are not frame evidence.
    """
    import numpy as np

    rgb = np.asarray(image.convert('RGB'), dtype=np.int16)
    height, width = rgb.shape[:2]
    pts = np.asarray(points)*[width,height]
    skew = max(abs(pts[0,1]-pts[1,1]),abs(pts[2,1]-pts[3,1]),
               abs(pts[0,0]-pts[3,0]),abs(pts[1,0]-pts[2,0]))
    if skew > max(4,min(width,height)*.015):
        return points, {'status':'unavailable','reason':'倾斜或曲页需人工核对四角。'}
    x0,y0,x1,y1 = bounds(pts.tolist())
    w,h = x1-x0,y1-y0
    if w < 40 or h < 24:
        return points, {'status':'unavailable','reason':'局部谱图区太小。'}
    ink = (rgb.max(axis=2)<220) & ((rgb.max(axis=2)-rgb.min(axis=2))<24)
    content = rgb.min(axis=2)<245

    def line(profile, target, radius, limit, inward, content_band=None, gap=3):
        lo,hi = max(0,round(target-radius)),min(len(profile),round(target+radius)+1)
        indices = np.flatnonzero(profile[lo:hi]>=.86)+lo
        if not len(indices): return None
        groups = np.split(indices,np.flatnonzero(np.diff(indices)>gap)+1)
        options = []
        for group in groups:
            if group[-1]-group[0]+1 > limit: continue
            if content_band is not None:
                start,end,band = content_band
                before = content[max(0,int(group[0])-band-2):max(0,int(group[0])-2),start:end]
                after = content[min(height,int(group[-1])+3):min(height,int(group[-1])+3+band),start:end]
                if not before.size or not after.size: continue
                # A spectrum-to-label boundary has texture on the spectrum
                # side. Shared borders between white annotation tiers do not.
                contrast = (float(after.mean())-float(before.mean()))*inward
                if contrast < .045: continue
            position = int(group[-1]+1 if inward>0 else group[0]-1)
            strength = float(profile[group].max())
            options.append((abs(position-target)/radius+.05*(1-strength),position,strength))
        if not options: return None
        options.sort()
        if len(options)>1 and abs(options[0][0]-options[1][0])<.045:
            return None
        return options[0][1:]

    left,right = max(0,round(x0+w*.04)),min(width,round(x1-w*.04))
    if right<=left: return points, {'status':'unavailable','reason':'局部图框无效。'}
    horizontal = ink[:,left:right].mean(axis=1)
    yr = max(8,min(height*.18,h*.4))
    texture_band = (left,right,max(6,min(32,round(h*.1))))
    top = line(horizontal,y0,yr,max(8,round(height*.015)),1,texture_band,gap=6)
    bottom = line(horizontal,y1,yr,max(8,round(height*.015)),-1,texture_band,gap=6)
    if top is None or bottom is None or bottom[0]-top[0] < h*.55:
        return points, {'status':'unavailable','reason':'未找到可独立核实的上下边框。'}
    vertical = ink[top[0]:bottom[0]+1].mean(axis=0)
    xr = max(10,min(width*.1,w*.18))
    left = line(vertical,x0,xr,max(5,round(width*.004)),1)
    right = line(vertical,x1,xr,max(5,round(width*.004)),-1)
    if left is None or right is None or right[0]-left[0] < w*.65:
        return points, {'status':'unavailable','reason':'未找到可独立核实的左右边框。'}
    x,r,y,b = left[0],right[0],top[0],bottom[0]
    corrected = [[x/width,y/height],[r/width,y/height],[r/width,b/height],[x/width,b/height]]
    # Each chosen horizontal must still span the final pair of verticals.
    if any(ink[max(0,v-2):min(height,v+3),x:r+1].mean(axis=1).max()<.86 for v in (y,b)):
        return points, {'status':'unavailable','reason':'边框交点不一致，请人工核对。'}
    aligned,axes=axis_centres(rgb,ink,(x,y,r,b))
    if aligned is None:
        return points,axes
    corrected=aligned
    shift = float(np.linalg.norm(np.asarray(corrected)*[width,height]-pts,axis=1).max())
    return corrected, {'status':'verified','max_shift_pixels':round(shift,2),
                       'line_support':[left[1],top[1],right[1],bottom[1]],'size':[width,height],
                       'axes':axes}


def corner_views(page_call, points):
    """Render four original-PDF close-ups, each with clean/marked panes."""
    x,y,r,b=bounds(points)
    pad_x=min(.055,max(.015,(r-x)*.12))
    pad_y=min(.04,max(.012,(b-y)*.45))
    pictures=[];metadata=[]
    for role,(px,py) in zip(('TL','TR','BR','BL'),points):
        region=[max(0,px-pad_x),max(0,py-pad_y),min(1,px+pad_x),min(1,py+pad_y)]
        detail=page_call({'width':1400,'region':region})
        with Image.open(io.BytesIO(base64.b64decode(detail['image'].split(',',1)[1]))) as raw:
            clean=Image.alpha_composite(Image.new('RGBA',raw.size,'white'),raw.convert('RGBA')).convert('RGB')
        local=local_points([[px,py]],detail['region'])[0]
        cx,cy=local[0]*clean.width,local[1]*clean.height
        marked=clean.copy();pen=ImageDraw.Draw(marked)
        pen.ellipse((cx-12,cy-12,cx+12,cy+12),outline='#e00080',width=2)
        pen.line((cx-6,cy,cx+6,cy),fill='#e00080',width=1)
        pen.line((cx,cy-6,cx,cy+6),fill='#e00080',width=1)
        view=Image.new('RGB',(clean.width*2+12,clean.height+36),'white')
        view.paste(clean,(0,36));view.paste(marked,(clean.width+12,36))
        pen=ImageDraw.Draw(view)
        pen.text((10,7),role+' - original',fill='black',font_size=20)
        pen.text((clean.width+22,7),role+' - axis intersection',fill='black',font_size=20)
        pictures.append(view)
        metadata.append(dict(corner=role,region=detail['region'],point=local,size=list(clean.size)))
    return pictures,metadata


SCHEMA = ('返回 JSON，包含 confirmed(布尔值)、corners:[[左上x,y],[右上x,y],[右下x,y],[左下x,y]]、'
          'duration(秒)、low/high(Hz)、axis(linear/log)、evidence(可见刻度原文及单位)。'
          '所有坐标均相对当前局部图片，左上原点，范围 0 到 1。'
          '四角对齐主坐标轴端点处的绘图区边界，以轴线中心为准，不向谱纹内部缩。'
          '下边对齐最低频率刻度的轴线，不能用紧邻它的谱纹末端代替。'
          '排除图外刻度文字、图例、额外留白、波形及相邻子图。'
          '倾斜谱图按实际四角给出。时长为时间端点之差，注意 ms 转秒及 kHz 转 Hz。'
          '缺失、模糊或不能从明确刻度算得的参数必须为 null，不能猜测 0 Hz 下限。'
          '若对象不是单段语音时频图、与邻图无法区分或曲页不能用四角表示，confirmed=false。')


def refine_figure(cfg, row, page_call, request, parse, encode):
    """Keep a reviewable proposal on failure; never auto-use an unchecked box."""
    coarse = row['inner']
    row['api_candidate'] = coarse[:]
    row['review'] = {'status':'needs_review', 'reason':'尚未完成局部精定位和复核。'}
    try:
        x, y, r, b = row['outer']
        x, y, r, b = min(x, coarse[0]), min(y, coarse[1]), max(r, coarse[2]), max(b, coarse[3])
        pad_x, pad_y = max(.025, (r-x)*.12), max(.025, (b-y)*.18)
        context = [max(0, x-pad_x), max(0, y-pad_y), min(1, r+pad_x), min(1, b+pad_y)]
        detail = page_call({'width':2400, 'region':context})
        with Image.open(io.BytesIO(base64.b64decode(detail['image'].split(',',1)[1]))) as raw:
            original = raw.convert('RGB')
        region = detail['region']
        row['review']['region'] = region
        tl, tt, tr, tb = coarse
        target = local_points([[tl, tt], [tr, tt], [tr, tb], [tl, tb]], region)
        prompt = ('局部精定位：这是从原 PDF 重新高清渲染的候选区域。'
                  '本次只定位粗框指定的同一个子图，粗框仅供寻找，可据图像修正。粗框四角：'
                  + json.dumps(target) + '。' + SCHEMA)
        proposal = parse(request(cfg, prompt, [detail['image']]))
        if not isinstance(proposal, dict) or proposal.get('confirmed') is False:
            raise PaperError('局部图未确认可用的独立语谱图。')
        points = same_target(proposal.get('corners'), region, coarse)
        row['api_proposal_corners'] = page_points(points, region)
        points, first_check = pixel_frame(original, points)
        row['review']['initial_pixel_frame'] = first_check
        points = same_target(points, region, coarse)
        row.update(corners=page_points(points, region), **parameters(proposal))
        row['inner'] = bounds(row['corners'])
        row['outer'] = context
        row['evidence'] = str(proposal.get('evidence', ''))[:800]
        overlay = original.copy()
        pen = ImageDraw.Draw(overlay)
        pixels = [(round(px*(overlay.width-1)), round(py*(overlay.height-1))) for px, py in points]
        pen.line(pixels + [pixels[0]], fill='#e00080', width=3)
        for i, point in enumerate(pixels):
            pen.ellipse((point[0]-5, point[1]-5, point[0]+5, point[1]+5), fill='#e00080')
            pen.text((point[0]+7, point[1]+7), str(i+1), fill='#e00080')
        closeups,view_metadata=corner_views(page_call,row['corners'])
        row['review']['corner_views']=view_metadata
        check = parse(request(cfg,
            '提取后二次核查：第一张是未标记的高清局部原图，第二张是同图的四角提取框。'
            '第3至6张依次为TL左上、TR右上、BR右下、BL左下的原PDF独立放大图；每张左半为原图，右半标出交点。'
            '逐角检查轴线交点，尤其底角须对齐最低频率刻度（如0 Hz）的轴线中心。'
            '相邻多条横线时结合伸出边框的刻度短线区分，不把谱纹末端当作0轴。'
            '请重新检查是否遗漏谱纹、误纳入图外文字/附加轴区域/邻图、四角顺序及刻度单位是否准确。'
            '不能只认同已有框。可修正四角和参数，返回最终完整结果及 confirmed:true/false。'
            '另返回 corner_checks:[左上通过,右上通过,右下通过,左下通过]，必须是4个布尔值。'
            '只有能从原图明确确认最终结果才填 true，否则填 false 并在 evidence 说明原因。'
            '当前四角：' + json.dumps(points) + '。当前参数：' + json.dumps(parameters(proposal)) + '。' + SCHEMA,
            [detail['image'], encode(overlay), *(encode(view) for view in closeups)]))
        if not isinstance(check, dict) or check.get('confirmed') is not True:
            reason = check.get('evidence') if isinstance(check, dict) else None
            raise PaperError(str(reason or '二次核查未通过。')[:500])
        checks=check.get('corner_checks')
        if not isinstance(checks,list) or len(checks)!=4 or not all(type(v) is bool for v in checks):
            raise PaperError('模型未返回四个角点各自的核查结果。')
        row['review']['corner_checks']=checks
        if not all(checks):
            failed='、'.join(name for name,ok in zip(('左上','右上','右下','左下'),checks) if not ok)
            raise PaperError(f'{failed}角未通过放大核查，请人工核对。')
        final = same_target(check.get('corners'), region, coarse)
        final, frame_check = pixel_frame(original, final)
        row['review']['pixel_frame'] = frame_check
        if frame_check['status'] != 'verified':
            raise PaperError(frame_check['reason'])
        if first_check['status']=='verified':
            import numpy as np
            disagreement = np.linalg.norm((np.asarray(final)-np.asarray(points))*original.size,axis=1).max()
            if disagreement > max(4,max(original.size)*.003):
                raise PaperError('两次定位匹配到不同边框，请人工核对。')
        final = same_target(final, region, coarse)
        if not isinstance(check.get('evidence'), str) or not check['evidence'].strip():
            raise PaperError('二次核查未提供可核对依据。')
        row.update(corners=page_points(final, region), **parameters(check))
        row['inner'] = bounds(row['corners'])
        row['evidence'] = check['evidence'][:800]
        row['review'].update(status='verified', reason='四角已对齐刻度轴线中心，并逐角放大复核。')
    except PaperError as exc:
        row['review']['reason'] = str(exc)
    return row
