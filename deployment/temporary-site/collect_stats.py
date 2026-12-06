"""Aggregate the site's anonymous nginx log. No visitor identifiers are stored.

Offsets are keyed by the first complete log line, so log rotation and gzip
compression do not count requests twice. A partial last line is retried later.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import gzip
import hashlib
import json
import os
import re
from bisect import bisect_right
from collections import Counter
from copy import deepcopy

DOWNLOAD_SINCE = '2026-10-12T00:00:00+08:00'
DOWNLOAD_REPOSITORIES = ('Nephelium/PhoneticToolbox', 'Nephelium/phonetic-ipa-ime', 'Nephelium/VoxFigura')
DOWNLOAD_KINDS = ('portable', 'installer', 'macos', 'ime')
ALL_ASSET_KINDS = ('portable', 'installer', 'macos', 'ime', 'vf_dl')
STAR_REPO = 'Nephelium/PhoneticToolbox'
VF_STAR_REPO = 'Nephelium/VoxFigura'


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def atomic_json(path, value, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def kind_of(row):
    k = row.get('kind')
    if k == 'web':
        return 'web' if row.get('method') == 'POST' and row.get('status') == 200 and row.get('webUse') == '1' else None
    if k == 'vf_gh_view':
        return 'vf_gh_view' if row.get('method') == 'POST' and row.get('status') == 200 and row.get('bytes', 0) > 0 else None
    if row.get('method') != 'GET' or k not in ('page', 'portable', 'installer', 'macos', 'ime', 'vf_page', 'vf_dl'):
        return None
    if row.get('status') not in (200, 206) or row.get('bytes', 0) <= 0:
        return None
    if k in ('page', 'vf_page'):
        return k if row['status'] == 200 else None
    # Only a whole-file request or a first range initiates a download.
    # Subsequent range chunks/resumes are deliberately excluded.
    if row.get('range', '') not in ('', '-') and not re.fullmatch(r'bytes=0-\d*', row['range']):
        return None
    return k


def backfill_macos(state, log_dir):
    """Once, recover only provable full GETs; combined logs lack Range headers.

    Raw access logs stay on the server. Persist only timestamps and aggregates.
    Already anonymously logged requests are subtracted before importing counts.
    """
    if 'macosBackfill' in state:
        return
    anonymous = Counter()
    for path in sorted(log_dir.glob('ptb-website-stats.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if kind_of(row) == 'macos':
                        anonymous[(int(datetime.fromisoformat(row['time']).timestamp()), row['status'], row['bytes'])] += 1
                except (ValueError, KeyError, TypeError):
                    continue
    remaining = anonymous.copy()
    events, seen, skipped_ranges = [], set(), 0
    pattern = re.compile(r'\[([^\]]+)\] "([A-Z]+) ([^ ]+) [^\"]+" (\d+) (\d+|-) "[^\"]*" "([^\"]*)"')
    mac_path = re.compile(r'^/releases/macos-arm64/[^/]+/PhoneticToolbox-[^/]+-macos[^/]+\.zip$')
    for path in sorted(log_dir.glob('access.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8', errors='replace') as stream:
            first = stream.readline()
            key = hashlib.sha256(first.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            stream.seek(0)
            for line in stream:
                match = pattern.search(line)
                if not match:
                    continue
                time, method, url, status, size, agent = match.groups()
                if method != 'GET' or not mac_path.fullmatch(url.split('?', 1)[0]):
                    continue
                if re.search(r'bot|crawler|spider|slurp|headless|PTB-Website-Verify', agent, re.I):
                    continue
                if status == '206':
                    skipped_ranges += 1
                    continue
                if status != '200' or size == '-' or int(size) <= 0:
                    continue
                stamp = int(datetime.strptime(time, '%d/%b/%Y:%H:%M:%S %z').timestamp())
                signature = (stamp, 200, int(size))
                if remaining[signature]:
                    remaining[signature] -= 1
                else:
                    events.append(stamp)
    all_events = sorted(events + [stamp for (stamp, _, _), count in anonymous.items() for _ in range(count)])
    tracked = all_events[0] if all_events else int(datetime.fromisoformat(now()).timestamp())
    history = {p[0]: [*p[:5], None] for p in state.get('history', [])}
    for stamp in sorted(set(all_events)):
        history.setdefault(stamp, [stamp, None, None, None, None, None])
    for stamp, point in history.items():
        point[5] = bisect_right(all_events, stamp) if stamp >= tracked else None
    state['history'] = sorted(history.values(), key=lambda p: p[0])
    state['counts']['macos'] += len(events)
    state['macosStartedAt'] = datetime.fromtimestamp(tracked, timezone.utc).isoformat(timespec='seconds')
    state['macosBackfill'] = {'imported': len(events), 'skippedUnverifiableRanges': skipped_ranges,
                            'completedAt': now(), 'source': 'retained-combined-log-GET-200'}


def backfill_ime(state, log_dir):
    """Once, recover only provable full GETs; combined logs lack Range headers.

    Raw access logs stay on the server. Persist only timestamps and aggregates.
    Already anonymously logged requests are subtracted before importing counts.
    """
    if 'imeBackfill' in state:
        return
    anonymous = Counter()
    for path in sorted(log_dir.glob('ptb-website-stats.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if kind_of(row) == 'ime':
                        anonymous[(int(datetime.fromisoformat(row['time']).timestamp()), row['status'], row['bytes'])] += 1
                except (ValueError, KeyError, TypeError):
                    continue
    remaining = anonymous.copy()
    events, seen, skipped_ranges = [], set(), 0
    pattern = re.compile(r'\[([^\]]+)\] "([A-Z]+) ([^ ]+) [^\"]+" (\d+) (\d+|-) "[^\"]*" "([^\"]*)"')
    ime_path = re.compile(r'^/releases/phonetic-ipa-ime/[^/]+/PhoneticIPA-[^/]+\.(?:zip|ipa|apk)$')
    for path in sorted(log_dir.glob('access.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8', errors='replace') as stream:
            first = stream.readline()
            key = hashlib.sha256(first.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            stream.seek(0)
            for line in stream:
                match = pattern.search(line)
                if not match:
                    continue
                time, method, url, status, size, agent = match.groups()
                if method != 'GET' or not ime_path.fullmatch(url.split('?', 1)[0]):
                    continue
                if re.search(r'bot|crawler|spider|slurp|headless|PTB-Website-Verify', agent, re.I):
                    continue
                if status == '206':
                    skipped_ranges += 1
                    continue
                if status != '200' or size == '-' or int(size) <= 0:
                    continue
                stamp = int(datetime.strptime(time, '%d/%b/%Y:%H:%M:%S %z').timestamp())
                signature = (stamp, 200, int(size))
                if remaining[signature]:
                    remaining[signature] -= 1
                else:
                    events.append(stamp)
    all_events = sorted(events + [stamp for (stamp, _, _), count in anonymous.items() for _ in range(count)])
    tracked = all_events[0] if all_events else int(datetime.fromisoformat(now()).timestamp())
    history = {p[0]: [*(p[:6] + [None] * max(0, 6-len(p))), None] for p in state.get('history', [])}
    for stamp in sorted(set(all_events)):
        history.setdefault(stamp, [stamp, None, None, None, None, None, None])
    for stamp, point in history.items():
        point[6] = bisect_right(all_events, stamp) if stamp >= tracked else None
    state['history'] = sorted(history.values(), key=lambda p: p[0])
    state['counts']['ime'] += len(events)
    state['imeStartedAt'] = datetime.fromtimestamp(tracked, timezone.utc).isoformat(timespec='seconds')
    state['imeBackfill'] = {'imported': len(events), 'skippedUnverifiableRanges': skipped_ranges,
                            'completedAt': now(), 'source': 'retained-combined-log-GET-200'}




def backfill_voxfigura(state, log_dir):
    """Once, recover provable GET 200 VoxFigura hits from retained access logs & recent stats logs."""
    if 'voxfiguraBackfill' in state:
        return
    ev_views = []
    ev_dls = []
    seen = set()
    skipped_ranges = 0
    pattern = re.compile(r'\[([^\]]+)\] "([A-Z]+) ([^ ]+) [^\"]+" (\d+) (\d+|-) "[^\"]*" "([^\"]*)"')
    vf_page_re = re.compile(r'^/voxfigura(?:/index\.html|/|/app/|/app/index\.html)$')
    vf_dl_re = re.compile(r'^/voxfigura/downloads/VoxFigura-(?:public|hackathon)-[\w.+-]+-win-(?:x64|arm64)(?:-[\w.+-]+)?\.exe$')

    for path in sorted(log_dir.glob('access.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8', errors='replace') as stream:
            first = stream.readline()
            if not first:
                continue
            key = hashlib.sha256(first.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            stream.seek(0)
            for line in stream:
                if '/voxfigura' not in line:
                    continue
                match = pattern.search(line)
                if not match:
                    continue
                tm, method, url, status, size, agent = match.groups()
                if method != 'GET' or size == '-' or int(size) <= 0:
                    continue
                if re.search(r'bot|crawler|spider|slurp|headless|PTB-Website-Verify', agent, re.I):
                    continue
                clean_url = url.split('?', 1)[0]
                if vf_page_re.fullmatch(clean_url):
                    if status == '200':
                        ev_views.append(int(datetime.strptime(tm, '%d/%b/%Y:%H:%M:%S %z').timestamp()))
                elif vf_dl_re.fullmatch(clean_url):
                    if status == '200':
                        ev_dls.append(int(datetime.strptime(tm, '%d/%b/%Y:%H:%M:%S %z').timestamp()))
                    elif status == '206':
                        skipped_ranges += 1

    # Also check any vf_gh_view already written to ptb-website-stats.log before collector update
    ev_gh = []
    for path in sorted(log_dir.glob('ptb-website-stats.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rt', encoding='utf-8', errors='replace') as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    k = kind_of(row)
                    if k == 'vf_gh_view':
                        ev_gh.append(int(datetime.fromisoformat(row['time']).timestamp()))
                except (ValueError, KeyError, TypeError):
                    continue

    all_events = sorted([(s, 'v') for s in ev_views] + [(s, 'g') for s in ev_gh] + [(s, 'd') for s in ev_dls])
    pts = {}
    rv = 0
    rg = 0
    rd = 0
    for s, k in all_events:
        if k == 'v' or k == 'g':
            if k == 'v':
                rv += 1
            else:
                rg += 1
        else:
            rd += 1
        pts[s // 60] = [s, rv + rg if (rv + rg) > 0 else None, rd if rd > 0 else None]

    state['counts']['vf_page'] = len(ev_views)
    state['counts']['vf_gh_view'] = len(ev_gh)
    state['counts']['vf_dl'] = len(ev_dls)
    state['voxfiguraHistory'] = sorted(pts.values(), key=lambda p: p[0])
    if ev_views or ev_gh:
        first_v = min([*(ev_views or []), *(ev_gh or [])])
        state['vfStartedAt'] = datetime.fromtimestamp(first_v, timezone.utc).isoformat(timespec='seconds')
    if ev_dls:
        state['vfDlStartedAt'] = datetime.fromtimestamp(min(ev_dls), timezone.utc).isoformat(timespec='seconds')
    state['voxfiguraBackfill'] = {
        'views': len(ev_views),
        'ghViews': len(ev_gh),
        'downloads': len(ev_dls),
        'skippedRanges': skipped_ranges,
        'completedAt': now(),
        'source': 'retained-access-log-GET-200',
    }


def history_points(log_dir,counts):
    """Recover only retained, timestamped anonymous log events; no invented past."""
    events={}
    for path in sorted(log_dir.glob('ptb-website-stats.log*')):
        if not path.is_file() or path.is_symlink():continue
        opener=gzip.open if path.suffix=='.gz' else open
        with opener(path,'rb') as stream:
            for line in stream:
                try:
                    row=json.loads(line);kind=kind_of(row)
                    stamp=int(datetime.fromisoformat(row['time']).timestamp())
                    if kind and kind not in ('macos', 'ime'):events[(stamp,row['id'])]=(stamp,kind)
                except (ValueError,TypeError,KeyError):continue
    totals={k:0 for k in ('page','portable','installer','web')}
    for _,kind in events.values():totals[kind]+=1
    if any(totals[k]>counts.get(k,0) for k in totals):return []
    running={k:counts.get(k,0)-totals[k] for k in totals};points={};web_started=False
    for stamp,kind in sorted(events.values()):
        running[kind]+=1;web_started=web_started or kind=='web'
        # Keep the last actual observation within each minute, not a guessed value.
        points[stamp//60]=[stamp,running['page'],running['portable']+running['installer'],running['web'] if web_started else None,None]
    return list(points.values())


def collect_update_zips(state, log_dir):
    """Recover the ZIP route absent from the anonymous map, without guessing ranges."""
    offsets = state.setdefault('updateZipOffsets', {})
    events = []
    pattern = re.compile(r'\[([^\]]+)\] "([A-Z]+) ([^ ]+) [^\"]+" (\d+) (\d+|-) "[^\"]*" "([^\"]*)"')
    package = re.compile(r'^/releases/windows-x64/(\d+)\.(\d+)\.(\d+)[^/]*/PhoneticToolbox-[^/]+-windows-x64-portable\.zip$')
    cutoff = datetime.fromisoformat(DOWNLOAD_SINCE).timestamp()
    for path in sorted(log_dir.glob('access.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as stream:
            first = stream.readline()
            if not first.endswith(b'\n'):
                continue
            key = hashlib.sha256(first).hexdigest()
            stream.seek(offsets.get(key, 0))
            while True:
                line = stream.readline()
                if not line or not line.endswith(b'\n'):
                    break
                match = pattern.search(line.decode('utf-8', errors='replace'))
                if match:
                    time, method, url, status, size, agent = match.groups()
                    version = package.fullmatch(url.split('?', 1)[0])
                    if (version and tuple(map(int, version.groups())) >= (3, 0, 0) and method == 'GET'
                            and size != '-' and int(size) > 0
                            and not re.search(r'bot|crawler|spider|slurp|headless|PTB-Website-Verify', agent, re.I)):
                        stamp = int(datetime.strptime(time, '%d/%b/%Y:%H:%M:%S %z').timestamp())
                        if stamp >= cutoff:
                            if status == '200':
                                events.append(stamp)
                            elif status == '206':
                                state['updateZipUnverifiableRanges'] = state.get('updateZipUnverifiableRanges', 0)+1
                offsets[key] = stream.tell()
    events.sort()
    if events:
        state['counts']['portable'] += len(events)
        state['updateZipEvents'] = sorted([*state.get('updateZipEvents', []), *events])
        # Correct only existing real samples; never invent an intervening total.
        for point in state.get('history', []):
            if point[2] is not None:
                point[2] += bisect_right(events, point[0])
        for point in state.get('githubDownloads', {}).get('history', []):
            point[4] += bisect_right(events, point[0])


def collect_vf_web_access_logs(state, log_dir, current_stamp):
    """Count VoxFigura /voxfigura/app/ GET 200 entries incrementally without nginx changes."""
    offsets = state.setdefault('vfAccessOffsets', {})
    had_backfill = 'vfWebBackfill' in state
    events = []
    pattern = re.compile(r'\[([^\]]+)\] "([A-Z]+) ([^ ]+) [^\"]+" (\d+) (\d+|-) "[^\"]*" "([^\"]*)"')
    vf_app_re = re.compile(r'^/voxfigura/app(?:/|/index\.html)$')
    for path in sorted(log_dir.glob('access.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        with (gzip.open if path.suffix == '.gz' else open)(path, 'rb') as stream:
            first = stream.readline()
            if not first.endswith(b'\n'):
                continue
            key = hashlib.sha256(first).hexdigest()
            stream.seek(offsets.get(key, 0))
            while True:
                line = stream.readline()
                if not line or not line.endswith(b'\n'):
                    break
                match = pattern.search(line.decode('utf-8', errors='replace'))
                if match:
                    tm, method, url, status, size, agent = match.groups()
                    if (method == 'GET' and status == '200' and size != '-' and int(size) > 0
                            and vf_app_re.fullmatch(url.split('?', 1)[0])
                            and not re.search(r'bot|crawler|spider|slurp|headless|PTB-Website-Verify', agent, re.I)):
                        events.append(int(datetime.strptime(tm, '%d/%b/%Y:%H:%M:%S %z').timestamp()))
                offsets[key] = stream.tell()
    events.sort()
    if events:
        base = state['counts'].get('vf_web', 0)
        state['counts']['vf_web'] = base + len(events)
        state.setdefault('vfWebStartedAt', datetime.fromtimestamp(events[0], timezone.utc).isoformat(timespec='seconds'))
        if not had_backfill:
            pts, running = {}, base
            for s in events:
                running += 1
                pts[s // 60] = [s, None, None, running, None]
            state['voxfiguraHistory'] = compact_history([*state.get('voxfiguraHistory', []), *pts.values()], current_stamp)
    if not had_backfill:
        state['vfWebBackfill'] = {'imported': len(events), 'completedAt': now(), 'source': 'access-log-GET-200'}


def align_voxfigura_history(state, current_stamp):
    """Project sparse VoxFigura backfill points onto the continuous server history timeline."""
    existing = state.get('voxfiguraHistory') or []
    seqs = {1: [], 2: [], 3: []}
    stars = {}
    for row in sorted(existing, key=lambda r: r[0]):
        if not isinstance(row, list) or len(row) < 3:
            continue
        ts = row[0]
        if len(row) > 1 and row[1] is not None and (seqs[1] or row[1] > 0):
            seqs[1].append((ts, row[1]))
        if len(row) > 2 and row[2] is not None:
            seqs[2].append((ts, row[2]))
        if len(row) > 3 and row[3] is not None:
            seqs[3].append((ts, row[3]))
        if len(row) > 4 and row[4] is not None:
            stars[ts] = row[4]
    first_ts = {col: seq[0][0] for col, seq in seqs.items() if seq}
    if not first_ts:
        state['vfHistoryAlignedV1'] = {'completedAt': now(), 'points': 0}
        return
    earliest = min(first_ts.values())
    stamps = sorted({
        *(row[0] for row in existing if isinstance(row, list) and row),
        *(row[0] for row in state.get('history', []) if isinstance(row, list) and row and row[0] >= earliest),
    })
    times = {col: [item[0] for item in seq] for col, seq in seqs.items()}
    rows = []
    for ts in stamps:
        row = [ts, None, None, None, stars.get(ts)]
        for col in (1, 2, 3):
            if col in first_ts and ts >= first_ts[col]:
                idx = bisect_right(times[col], ts) - 1
                if idx >= 0:
                    row[col] = seqs[col][idx][1]
        rows.append(row)
    state['voxfiguraHistory'] = compact_history(rows, current_stamp)
    state['vfHistoryAlignedV1'] = {'completedAt': now(), 'points': len(state['voxfiguraHistory'])}


def backfill_vf_stars(state, star_timestamps, current_stamp):
    """Once, backfill exact historical starred_at timestamps for VoxFigura."""
    if 'vfStarsBackfill' in state:
        return
    stamps = sorted(int(t) for t in star_timestamps if 0 < int(t) <= current_stamp)
    if not stamps:
        return
    first_star = stamps[0]
    existing = state.get('voxfiguraHistory') or []
    live_start = min(
        (row[0] for row in existing if isinstance(row, list) and len(row) > 4 and row[4] is not None),
        default=current_stamp + 1,
    )
    seqs = {1: [], 2: [], 3: []}
    stars = {}
    for row in sorted(existing, key=lambda r: r[0]):
        if not isinstance(row, list) or len(row) < 3:
            continue
        ts = row[0]
        if len(row) > 1 and row[1] is not None and (seqs[1] or row[1] > 0):
            seqs[1].append((ts, row[1]))
        if len(row) > 2 and row[2] is not None:
            seqs[2].append((ts, row[2]))
        if len(row) > 3 and row[3] is not None:
            seqs[3].append((ts, row[3]))
        if ts >= live_start and len(row) > 4 and row[4] is not None:
            stars[ts] = row[4]
    first_ts = {col: seq[0][0] for col, seq in seqs.items() if seq}
    earliest_existing = min(first_ts.values()) if first_ts else first_star
    lower_bound = min(first_star, earliest_existing)
    all_ts = sorted({
        *(row[0] for row in existing if isinstance(row, list) and row),
        *(row[0] for row in state.get('history', []) if isinstance(row, list) and row and row[0] >= lower_bound),
        *(s for s in stamps if s < live_start),
    })
    times = {col: [item[0] for item in seq] for col, seq in seqs.items()}
    rows = []
    for ts in all_ts:
        if first_star <= ts < live_start:
            star_val = bisect_right(stamps, ts)
        elif ts >= live_start:
            star_val = stars.get(ts)
        else:
            star_val = None
        row = [ts, None, None, None, star_val]
        for col in (1, 2, 3):
            if col in first_ts and ts >= first_ts[col]:
                idx = bisect_right(times[col], ts) - 1
                if idx >= 0:
                    row[col] = seqs[col][idx][1]
        rows.append(row)
    state['voxfiguraHistory'] = compact_history(rows, current_stamp)
    state['vfStarsBackfill'] = {
        'imported': len(stamps),
        'firstStarredAt': datetime.fromtimestamp(first_star, timezone.utc).isoformat(timespec='seconds'),
        'completedAt': now(),
        'source': 'github-stargazers-starred_at',
    }


def compact_history(points,current):
    columns = max((len(point) for point in points), default=5)
    points = [point + [None] * (columns - len(point)) for point in points]
    buckets={}
    for point in sorted(points,key=lambda p:p[0]):
        age=current-point[0]
        width=60 if age<2*86400 else 3600 if age<90*86400 else 86400
        bucket=buckets.setdefault((width,point[0]//width),{})
        # Each metric has its own sampling cadence. Keep its last real sample,
        # at the original timestamp, even when a later row has no Star sample.
        for column in range(1,columns):
            if point[column] is not None:bucket[column]=point
    retained={}
    for bucket in buckets.values():
        for point in bucket.values():
            previous=retained.get(point[0],[point[0]]+[None]*(columns-1))
            retained[point[0]]=[point[0],*[point[i] if point[i] is not None else previous[i] for i in range(1,columns)]]
    return sorted(retained.values(),key=lambda p:p[0])


def github_get_json_cached(url, etag_cache=None, max_bytes=None):
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
    headers = {'Accept': 'application/vnd.github+json', 'User-Agent': 'PhoneticToolbox-Website-Stats'}
    cached = etag_cache.get(url) if isinstance(etag_cache, dict) else None
    if cached and cached.get('etag') and 'data' in cached:
        headers['If-None-Match'] = cached['etag']
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=8) as response:
            raw = response.read(max_bytes) if max_bytes else response.read()
            data = json.loads(raw)
            etag = response.headers.get('ETag')
            if isinstance(etag_cache, dict) and etag:
                etag_cache[url] = {'etag': etag, 'data': data}
            return data
    except HTTPError as err:
        if err.code == 304 and cached and 'data' in cached:
            return cached['data']
        raise


def github_stars(etag_cache=None, repo=STAR_REPO):
    data = github_get_json_cached(f'https://api.github.com/repos/{repo}', etag_cache, 131072)
    count = data['stargazers_count']
    if type(count) is not int or count < 0:
        raise ValueError('Invalid GitHub statistics')
    return count


def github_asset_kind(repository, tag, name):
    """Count application packages only; metadata, sources and repair kits are excluded."""
    if repository == DOWNLOAD_REPOSITORIES[0]:
        version = re.fullmatch(r'v?(\d+)\.(\d+)\.(\d+)(?:([-+]).*)?', tag)
        if not version or tuple(map(int, version.groups()[:3])) < (3, 0, 0):
            return None
        if tuple(map(int, version.groups()[:3])) == (3, 0, 0) and version[4] == '-':
            return None
        if name == 'PhoneticToolbox-windows-x64.exe':
            return 'portable'
        if re.fullmatch(r'PhoneticToolbox-[\w.+-]+-windows-x64-setup\.exe', name):
            return 'installer'
        if re.fullmatch(r'PhoneticToolbox-[\w.+-]+-windows-x64-portable\.zip', name):
            return 'portable'
        if re.fullmatch(r'PhoneticToolbox-[\w.+-]+-macos[^/]+\.zip', name):
            return 'macos'
    if repository == DOWNLOAD_REPOSITORIES[1]:
        if re.fullmatch(r'PhoneticIPA-(?:Windows|macOS|Android|iOS)-\d[^/]*\.(?:zip|apk|ipa)', name):
            return 'ime'
    if repository == DOWNLOAD_REPOSITORIES[2]:
        if re.fullmatch(r'VoxFigura-(?:public|hackathon)-[\w.+-]+-win-(?:x64|arm64)(?:-[\w.+-]+)?\.exe', name):
            return 'vf_dl'
    return None


def github_download_assets(fetch_json=None, etag_cache=None):
    """Read complete public snapshots. A failure never becomes an empty snapshot."""
    if fetch_json is None:
        def fetch_json(url):
            return github_get_json_cached(url, etag_cache)
    result = []
    for repository in DOWNLOAD_REPOSITORIES:
        page = 1
        while True:
            releases = fetch_json(f'https://api.github.com/repos/{repository}/releases?per_page=100&page={page}')
            if not isinstance(releases, list):
                raise ValueError('Invalid GitHub release snapshot')
            for release in releases:
                if release.get('draft') or not release.get('published_at'):
                    continue
                for asset in release['assets']:
                    kind = github_asset_kind(repository, release['tag_name'], asset['name'])
                    if kind:
                        result.append({'key': repository + '/' + str(asset['id']), 'kind': kind,
                                       'count': asset['download_count'], 'createdAt': asset['created_at'],
                                       'tag': release['tag_name'], 'name': asset['name']})
            if len(releases) < 100:
                break
            page += 1
    return result


def merge_github_downloads(previous, assets, observed_at, counts):
    """Record unknown-time initial counts at their first actual observation."""
    # Validate the entire snapshot before modifying any persistent counters.
    seen = set()
    for asset in assets:
        if asset['key'] in seen or asset['kind'] not in ALL_ASSET_KINDS:
            raise ValueError('Invalid or duplicate GitHub asset identity')
        seen.add(asset['key'])
        if type(asset['count']) is not int or asset['count'] < 0:
            raise ValueError('Invalid GitHub download count')
        created = datetime.fromisoformat(asset['createdAt'].replace('Z', '+00:00'))
        if created.tzinfo is None or created > datetime.fromisoformat(observed_at):
            raise ValueError('Invalid GitHub asset timestamp')
    ledger = deepcopy(previous) if previous else {
        'startedAt': observed_at, 'assets': {}, 'totals': dict.fromkeys(ALL_ASSET_KINDS, 0),
        'untimed': dict.fromkeys(ALL_ASSET_KINDS, 0), 'history': [], 'vfHistory': []}
    ledger['totals'].setdefault('vf_dl', 0)
    ledger['untimed'].setdefault('vf_dl', 0)
    ledger.setdefault('vfHistory', [])
    if ledger.get('historyBasis') != 'cumulative-totals':
        imported = ledger['untimed']
        for point in ledger['history']:
            for column, addition in enumerate((imported['portable']+imported['installer'], imported['macos'], imported['ime']), 1):
                point[column] += addition
        ledger['historyBasis'] = 'cumulative-totals'
    started = datetime.fromisoformat(ledger['startedAt'])
    cutoff = datetime.fromisoformat(DOWNLOAD_SINCE)
    for asset in assets:
        old = ledger['assets'].get(asset['key'])
        if old and old['kind'] != asset['kind']:
            raise ValueError('GitHub asset classification changed')
        if old:
            delta = max(0, asset['count'] - old['count'])
            old['count'] = max(old['count'], asset['count'])
            ledger['totals'][asset['kind']] += delta
        else:
            created = datetime.fromisoformat(asset['createdAt'].replace('Z', '+00:00'))
            # Pre-cutoff cumulative downloads cannot be assigned to this period.
            credited = asset['count'] if created >= cutoff else 0
            ledger['assets'][asset['key']] = dict(asset, excludedBeforeCutoff=asset['count']-credited)
            ledger['totals'][asset['kind']] += credited
            if created < started:
                ledger['untimed'][asset['kind']] += credited
    totals = ledger['totals']
    stamp = int(datetime.fromisoformat(observed_at).timestamp())
    # Also retain the actual server sample at this observation, even after compaction.
    point = [stamp, totals['portable']+totals['installer'], totals['macos'], totals['ime'],
             counts['portable']+counts['installer'], counts.get('macos') or None, counts.get('ime') or None]
    ledger['history'] = compact_history([*ledger['history'], point], stamp)
    vf_pt = [stamp, totals.get('vf_dl', 0), counts.get('vf_dl', 0)]
    ledger['vfHistory'] = compact_history([*ledger.get('vfHistory', []), vf_pt], stamp)
    ledger['updatedAt'] = observed_at
    return ledger



def combined_voxfigura_history(vf_history, ledger):
    vf_snaps = (ledger or {}).get('vfHistory', [])
    timestamps = [p[0] for p in vf_snaps]
    first_gh_ts = timestamps[0] if vf_snaps and any(p[1] for p in vf_snaps) else None
    points = {p[0]: [p[0], *(p + [None] * (5 - len(p)))[1:5]] for p in (vf_history or [])}
    for p in vf_snaps:
        row = points.setdefault(p[0], [p[0], None, p[2], None, None])
        if row[2] is None and p[2] is not None:
            row[2] = p[2]
    result = []
    for stamp, source in sorted(points.items()):
        point = source.copy()
        if first_gh_ts is not None and stamp < first_gh_ts:
            point[2] = None
        else:
            index = bisect_right(timestamps, stamp) - 1
            if index >= 0 and point[2] is not None:
                point[2] += vf_snaps[index][1]
        if any(v is not None for v in point[1:]):
            result.append(point)
    return result


def combined_download_history(history, ledger):
    if not ledger:
        return history
    snapshots = ledger['history']
    if ledger.get('historyBasis') != 'cumulative-totals':
        imported = ledger['untimed']
        additions = (imported['portable']+imported['installer'], imported['macos'], imported['ime'])
        snapshots = [[p[0], *(p[i]+additions[i-1] for i in (1,2,3)), *p[4:]] for p in snapshots]
    timestamps = [p[0] for p in snapshots]
    points = {p[0]: p + [None] * (7-len(p)) for p in history}
    for p in snapshots:
        points.setdefault(p[0], [p[0], None, p[4], None, None, p[5], p[6]])
    result = []
    for stamp, source in sorted(points.items()):
        point = source.copy()
        index = bisect_right(timestamps, stamp)-1
        if index >= 0:
            for column, addition in zip((2, 5, 6), snapshots[index][1:4]):
                if point[column] is not None or addition:
                    point[column] = (point[column] or 0) + addition
        result.append(point)
    return result


def collect(log_dir, state_path, public_path, *, fetch_stars=None, fetch_downloads=None,
            backfill_access_logs=False, backfill_ime_access_logs=False, fetch_vf_stars=None,
            vf_star_timestamps=None):
    if state_path.exists():
        state = json.loads(state_path.read_text('utf-8'))
        assert state['schema'] == 1
    else:
        state = {'schema': 1, 'startedAt': now(), 'counts': {'page': 0, 'portable': 0, 'installer': 0}, 'offsets': {}, 'invalidLines': 0}
    state['counts'].setdefault('web',0)
    state['counts'].setdefault('macos',0)
    state['counts'].setdefault('ime',0)
    state['counts'].setdefault('vf_page',0)
    state['counts'].setdefault('vf_gh_view',0)
    state['counts'].setdefault('vf_dl',0)
    state['counts'].setdefault('vf_web',0)
    etags = state.setdefault('githubEtags', {})
    had_vf_backfill = 'voxfiguraBackfill' in state
    for path in sorted(log_dir.glob('ptb-website-stats.log*')):
        if not path.is_file() or path.is_symlink():
            continue
        opener = gzip.open if path.suffix == '.gz' else open
        with opener(path, 'rb') as stream:
            first = stream.readline()
            if not first.endswith(b'\n'):
                continue
            key = hashlib.sha256(first).hexdigest()
            offset = state['offsets'].get(key, 0)
            stream.seek(offset)
            while True:
                line = stream.readline()
                if not line or not line.endswith(b'\n'):
                    break
                try:
                    row = json.loads(line)
                    kind = kind_of(row)
                    if kind:
                        state['counts'][kind] += 1
                except (ValueError, TypeError, AttributeError):
                    state['invalidLines'] += 1
                offset = stream.tell()
            state['offsets'][key] = offset
    state['updatedAt'] = now()
    counts = state['counts']
    stamp=int(datetime.fromisoformat(state['updatedAt']).timestamp())
    if 'history' not in state:state['history']=history_points(log_dir,counts)
    collect_update_zips(state, log_dir)
    if backfill_access_logs:
        backfill_macos(state, log_dir)
    if backfill_ime_access_logs:
        backfill_ime(state, log_dir)
    if not had_vf_backfill:
        backfill_voxfigura(state, log_dir)
    collect_vf_web_access_logs(state, log_dir, stamp)
    if not had_vf_backfill or not state.get('vfHistoryAlignedV1'):
        align_voxfigura_history(state, stamp)
    if vf_star_timestamps is not None:
        backfill_vf_stars(state, vf_star_timestamps, stamp)
    if counts['vf_page'] + counts['vf_gh_view'] > 0:
        state.setdefault('vfStartedAt', state['updatedAt'])
    if counts['vf_dl'] > 0:
        state.setdefault('vfDlStartedAt', state['updatedAt'])
    if counts['vf_web'] > 0:
        state.setdefault('vfWebStartedAt', state['updatedAt'])
    stars=state.get('github',{})
    last=int(datetime.fromisoformat(stars['updatedAt']).timestamp()) if stars.get('updatedAt') else 0
    if fetch_stars is not None and stamp-state.get('githubAttempt',0)>=600:
        state['githubAttempt']=stamp
        try:state['github']={'count':fetch_stars(),'updatedAt':state['updatedAt']};stars=state['github'];last=stamp
        except Exception:pass  # Preserve the last sample/time; do not fabricate zero.
    vf_stars=state.get('vfGithub',{})
    vf_last=int(datetime.fromisoformat(vf_stars['updatedAt']).timestamp()) if vf_stars.get('updatedAt') else 0
    if fetch_vf_stars is not None and (not vf_stars or stamp-state.get('vfGithubAttempt',0)>=600):
        state['vfGithubAttempt']=stamp
        try:state['vfGithub']={'count':fetch_vf_stars(),'updatedAt':state['updatedAt']};vf_stars=state['vfGithub'];vf_last=stamp
        except Exception:pass
    # On initial VoxFigura integration run, allow immediate release snapshot check once.
    force_vf_gh = bool(state.get('githubDownloads')) and 'vf_dl' not in state['githubDownloads'].get('totals', {})
    if fetch_downloads is not None and (force_vf_gh or stamp-state.get('githubDownloadsAttempt', 0) >= 600):
        state['githubDownloadsAttempt'] = stamp
        try:
            state['githubDownloads'] = merge_github_downloads(state.get('githubDownloads'),
                fetch_downloads(), state['updatedAt'], counts)
            state.pop('githubDownloadsError', None)
        except Exception as error:
            state['githubDownloadsError'] = type(error).__name__
    macos_enabled = bool(state.get('macosStartedAt')) or counts['macos'] > 0
    if macos_enabled:
        state.setdefault('macosStartedAt', state['updatedAt'])
    ime_enabled = bool(state.get('imeStartedAt')) or counts['ime'] > 0
    if ime_enabled: state.setdefault('imeStartedAt', state['updatedAt'])
    point=[stamp,counts['page'],counts['portable']+counts['installer'],counts['web'],stars.get('count') if last==stamp else None,
           counts['macos'] if macos_enabled else None, counts['ime'] if ime_enabled else None]
    state['history']=compact_history([*state['history'],point],stamp)
    vf_views_total = counts['vf_page'] + counts['vf_gh_view']
    vf_pt = [stamp, vf_views_total if (state.get('vfStartedAt') or vf_views_total > 0) else None,
             counts['vf_dl'] if (state.get('vfDlStartedAt') or counts['vf_dl'] > 0) else None,
             counts['vf_web'] if (state.get('vfWebStartedAt') or counts['vf_web'] > 0) else None,
             vf_stars.get('count') if vf_last == stamp else None]
    state['voxfiguraHistory'] = compact_history([*state.get('voxfiguraHistory', []), vf_pt], stamp)
    atomic_json(state_path, state, 0o600)
    ledger = state.get('githubDownloads')
    merged = {k: counts[k] + (ledger['totals'][k] if ledger else 0) for k in DOWNLOAD_KINDS}
    vf_gh_dl = ledger['totals'].get('vf_dl', 0) if ledger else 0
    vf_gh_untimed = ledger['untimed'].get('vf_dl', 0) if ledger else 0
    public = {'schema': 1, 'startedAt': state['startedAt'], 'updatedAt': state['updatedAt'],
              'pageViews': counts['page'], 'downloads': {'total': sum(merged.values()),
              'windows': merged['portable'] + merged['installer'], 'macos': merged['macos'] if macos_enabled or merged['macos'] else None,
              'portable': merged['portable'], 'installer': merged['installer'], 'macosStartedAt': state.get('macosStartedAt'),
              'ime': merged['ime'] if ime_enabled or merged['ime'] else None, 'imeStartedAt': state.get('imeStartedAt')},'webUses':counts['web'],
              'github':stars or None,'historyUpdatedAt':state['updatedAt'],
              'voxfigura': {
                  'pageViews': vf_views_total,
                  'pageViewsDomestic': counts['vf_page'],
                  'pageViewsGithub': counts['vf_gh_view'],
                  'downloads': counts['vf_dl'] + vf_gh_dl,
                  'downloadsDomestic': counts['vf_dl'],
                  'downloadsGithub': vf_gh_dl,
                  'untimedGithub': vf_gh_untimed,
                  'webUses': counts['vf_web'],
                  'webUsesStartedAt': state.get('vfWebStartedAt'),
                  'github': vf_stars or None,
                  'startedAt': state.get('vfStartedAt'),
                  'downloadsStartedAt': state.get('vfDlStartedAt') or (ledger['updatedAt'] if vf_gh_dl else None),
              }}
    if ledger:
        unknown = ledger['untimed']
        public['downloads'].update({'untimed': {'total': sum(unknown.get(k, 0) for k in DOWNLOAD_KINDS),
            'windows': unknown['portable']+unknown['installer'], 'macos': unknown['macos'], 'ime': unknown['ime']},
            'observedSince': ledger['startedAt'], 'sampledAt': ledger['updatedAt'], 'since': DOWNLOAD_SINCE})
    atomic_json(public_path, public, 0o644)
    atomic_json(public_path.with_name('site-stats-history.json'),{'schema':1,'columns':['timestamp','pageViews','windowsDownloads','webUses','githubStars','macosDownloads','imeDownloads'],
        'updatedAt':state['updatedAt'],'points':combined_download_history(state['history'], ledger),
        'source':'anonymous-server-log-and-snapshots', 'downloadTimeBasis': 'log timestamps where available; untimed counts imported at first observation'},0o644)
    atomic_json(public_path.with_name('voxfigura-stats-history.json'),{'schema':1,'columns':['timestamp','pageViews','downloads','webUses','githubStars'],
        'updatedAt':state['updatedAt'],'points':combined_voxfigura_history(state.get('voxfiguraHistory', []), ledger),
        'source':'anonymous-server-log-and-snapshots', 'downloadTimeBasis': 'log timestamps where available; GitHub Release counts imported at first observation'},0o644)
    return public


def main():
    import fcntl  # Linux service; the pure collector can also be tested on Windows.
    parser = argparse.ArgumentParser()
    parser.add_argument('--log-dir', type=Path, default=Path('/var/log/nginx'))
    parser.add_argument('--state', type=Path, default=Path('/var/lib/phonetictoolbox-website-stats/state.json'))
    parser.add_argument('--public', type=Path, default=Path('/var/www/phonetictoolbox-coming-soon/site-stats.json'))
    parser.add_argument('--backfill-macos-access-logs', action='store_true')
    parser.add_argument('--backfill-ime-access-logs', action='store_true')
    parser.add_argument('--backfill-vf-stars-file', type=Path)
    args = parser.parse_args()
    vf_star_stamps = json.loads(args.backfill_vf_stars_file.read_text('utf-8')) if args.backfill_vf_stars_file else None
    args.state.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with args.state.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # ETag cache persisted cleanly in state['githubEtags'] via mutable default in collect if needed;
        etag_holder = json.loads(args.state.read_text('utf-8')).get('githubEtags', {}) if args.state.exists() else {}
        collect(args.log_dir, args.state, args.public,
                fetch_stars=lambda: github_stars(etag_holder),
                fetch_downloads=lambda: github_download_assets(etag_cache=etag_holder),
                fetch_vf_stars=lambda: github_stars(etag_holder, repo=VF_STAR_REPO),
                backfill_access_logs=args.backfill_macos_access_logs, backfill_ime_access_logs=args.backfill_ime_access_logs,
                vf_star_timestamps=vf_star_stamps)
        if args.state.exists() and etag_holder:
            st = json.loads(args.state.read_text('utf-8'))
            if st.get('githubEtags') != etag_holder:
                st['githubEtags'] = etag_holder
                atomic_json(args.state, st, 0o600)


if __name__ == '__main__':
    main()
