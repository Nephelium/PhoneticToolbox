"""Focused regression checks for counting, resume requests and log rotation."""
from pathlib import Path
import gzip
import json
import tempfile
import unittest
from collect_stats import (collect, kind_of, compact_history, github_asset_kind,
                          github_download_assets, merge_github_downloads, combined_download_history)
from unittest.mock import patch


class StatisticsTests(unittest.TestCase):
    def test_sparse_star_samples_survive_compaction(self):
        points=[[120,1,0,0,33],[125,2,0,0,None],[180,2,1,0,None]]
        self.assertEqual(compact_history(points,180),points)
        self.assertEqual(compact_history(points,180+3*86400),[points[0],points[-1]])

    def test_web_usage_is_new_workspace_only(self):
        row=dict(method='POST',status=200,kind='web',webUse='1')
        self.assertEqual(kind_of(row),'web')
        for patch in [dict(method='GET'),dict(status=401),dict(webUse='0'),dict(webUse='')]:
            self.assertIsNone(kind_of(dict(row,**patch)))

    def test_history_backfill_and_github_failure_are_truthful(self):
        with tempfile.TemporaryDirectory(prefix='ptb-stats-history-') as tmp:
            root=Path(tmp);state=root/'state.json';public=root/'public.json'
            lines=[dict(id='one',time='2026-10-12T10:23:40+00:00',method='GET',status=200,kind='page',bytes=5),
                   dict(id='two',time='2026-10-12T11:25:40+00:00',method='GET',status=200,kind='installer',bytes=5)]
            (root/'ptb-website-stats.log').write_text(''.join(json.dumps(x)+'\n' for x in lines))
            value=collect(root,state,public,fetch_stars=lambda:33)
            points=json.loads((root/'site-stats-history.json').read_text())['points']
            self.assertEqual(points[0][1:5],[1,0,None,None])
            self.assertEqual(points[-1][1:5],[1,1,0,33])
            self.assertIsNone(points[-1][5])
            saved=json.loads(state.read_text());saved['githubAttempt']=0;state.write_text(json.dumps(saved))
            def failure():raise OSError('synthetic offline')
            second=collect(root,state,public,fetch_stars=failure)
            self.assertEqual(second['github'],value['github'])
            self.assertEqual(second['pageViews'],1)

    def test_request_semantics(self):
        base = dict(method='GET', status=200, kind='portable', bytes=100, range='')
        self.assertEqual(kind_of(base), 'portable')
        self.assertEqual(kind_of(dict(base, status=206, range='bytes=0-1023')), 'portable')
        self.assertEqual(kind_of(dict(base, kind='macos')), 'macos')
        self.assertEqual(kind_of(dict(base, kind='macos',status=206,range='bytes=0-1023')), 'macos')
        self.assertIsNone(kind_of(dict(base, kind='macos',status=206,range='bytes=1024-')))
        for patch in [dict(method='HEAD'), dict(status=404), dict(bytes=0), dict(kind='asset'),
                      dict(range='bytes=1024-'), dict(range='bytes=-100'), dict(range='bytes=0-20,40-60')]:
            self.assertIsNone(kind_of(dict(base, **patch)))
        self.assertEqual(kind_of(dict(base, kind='page')), 'page')
        self.assertIsNone(kind_of(dict(base, kind='page', status=206)))

    def test_increment_rotation_compression_partial_and_restart(self):
        with tempfile.TemporaryDirectory(prefix='ptb-website-stats-') as tmp:
            root = Path(tmp)
            log = root / 'ptb-website-stats.log'
            state, public = root / 'state.json', root / 'public.json'
            def line(id, kind='page'):
                return (json.dumps(dict(id=id, method='GET', status=200, bytes=200, kind=kind))+'\n').encode()
            log.write_bytes(line('a') + line('b', 'installer'))
            first = collect(root, state, public)
            self.assertEqual(first['pageViews'], 1)
            self.assertEqual(first['downloads']['total'], 1)
            self.assertEqual(collect(root, state, public)['pageViews'], 1)
            log.rename(root / 'ptb-website-stats.log.1')
            log.write_bytes(line('c') + line('d')[:-2])
            self.assertEqual(collect(root, state, public)['pageViews'], 2)
            with log.open('ab') as f: f.write(line('d')[-2:])
            with gzip.open(root / 'ptb-website-stats.log.1.gz', 'wb') as f:
                f.write((root / 'ptb-website-stats.log.1').read_bytes())
            result = collect(root, state, public)
            self.assertEqual(result['pageViews'], 3)
            self.assertEqual(result['downloads']['total'], 1)
            self.assertEqual(result['startedAt'], first['startedAt'])
            self.assertNotIn('offsets', json.loads(public.read_text()))
            state.write_text('{broken', encoding='utf-8')
            with self.assertRaises(ValueError): collect(root, state, public)
            self.assertEqual(json.loads(public.read_text())['pageViews'], 3)

    def test_macos_backfill_preserves_history_and_deduplicates_live_requests(self):
        with tempfile.TemporaryDirectory(prefix='ptb-macos-stats-') as tmp:
            root=Path(tmp);state=root/'state.json';public=root/'public.json'
            before=1792221600
            original=[[before-3600,12,20,3,33],[before+300,13,20,3,None]]
            state.write_text(json.dumps(dict(schema=1,startedAt='2026-10-12T10:23:30+00:00',
                counts=dict(page=13,portable=8,installer=12,web=3),offsets={},invalidLines=0,history=original)))
            def access(time,status=200,agent='Mozilla/5.0',method='GET',size=123):
                return f'198.51.100.1 - - [17/Oct/2026:{time} +0800] "{method} /releases/macos-arm64/3.0.3/PhoneticToolbox-3.0.3-macos14-arm64-preview-r6.zip HTTP/1.1" {status} {size} "-" "{agent}"\n'
            log=access('18:01:00')+access('18:02:00',206)+access('18:03:00',agent='PTB-Website-Verify')+access('18:04:00',method='HEAD')+access('18:05:00',size=0)+access('18:06:00')
            (root/'access.log.1').write_text(log)
            with gzip.open(root/'access.log.1.gz','wt') as stream:stream.write(log)
            anonymous=dict(id='mac-live',time='2026-10-17T18:06:00+08:00',method='GET',kind='macos',status=200,bytes=123,range='')
            (root/'ptb-website-stats.log').write_text(json.dumps(anonymous)+'\n')
            result=collect(root,state,public,backfill_access_logs=True)
            self.assertEqual(result['downloads'],dict(total=22,windows=20,macos=2,portable=8,installer=12,macosStartedAt='2026-10-17T10:01:00+00:00',ime=None,imeStartedAt=None))
            saved=json.loads(state.read_text())
            self.assertEqual(saved['macosBackfill']['imported'],1)
            self.assertEqual(saved['macosBackfill']['skippedUnverifiableRanges'],1)
            by_time={p[0]:p for p in saved['history']}
            for p in original:self.assertEqual(by_time[p[0]][:5],p)
            self.assertIsNone(by_time[original[0][0]][5])
            self.assertEqual(collect(root,state,public,backfill_access_logs=True)['downloads']['macos'],2)
            self.assertNotIn('198.51.100.1',public.read_text())
            self.assertNotIn('Mozilla',state.read_text())

    def test_macos_live_rotation_and_compaction(self):
        with tempfile.TemporaryDirectory(prefix='ptb-macos-live-') as tmp:
            root=Path(tmp);state=root/'state.json';public=root/'public.json'
            row=dict(id='a',time='2026-10-17T18:01:00+08:00',method='GET',kind='macos',status=206,bytes=123,range='bytes=0-1023')
            log=root/'ptb-website-stats.log';log.write_text(json.dumps(row)+'\n')
            self.assertEqual(collect(root,state,public,backfill_access_logs=True)['downloads']['macos'],1)
            log.rename(root/'ptb-website-stats.log.1')
            log.write_text(json.dumps(dict(row,id='b',range='bytes=1024-'))+'\n')
            self.assertEqual(collect(root,state,public)['downloads']['macos'],1)
            points=[[120,1,2,3,33,None],[125,None,None,None,None,1],[180,2,3,3,None,1]]
            self.assertIn(points[0],compact_history(points,180+3*86400))
            self.assertIn(points[-1],compact_history(points,180+3*86400))


class GitHubDownloadTests(unittest.TestCase):
    counts = dict(portable=236, installer=301, macos=69, ime=111)
    first = '2026-10-30T00:00:00+00:00'
    later = '2026-10-30T00:10:00+00:00'

    def asset(self, key='repo/1', kind='installer', count=5, created='2026-10-25T00:00:00Z'):
        return dict(key=key, kind=kind, count=count, createdAt=created, tag='v3.1.2', name='package.exe')

    def test_package_version_and_metadata_filters(self):
        repo='Nephelium/PhoneticToolbox'
        for tag in ('v2.1.4', 'v3.0.0-preview.1', 'invalid'):
            self.assertIsNone(github_asset_kind(repo,tag,'PhoneticToolbox-windows-x64.exe'))
        self.assertEqual(github_asset_kind(repo,'v3.0.0','PhoneticToolbox-windows-x64.exe'),'portable')
        self.assertEqual(github_asset_kind(repo,'v3.1.2','PhoneticToolbox-3.1.2-windows-x64-setup.exe'),'installer')
        self.assertEqual(github_asset_kind(repo,'v3.1.1','PhoneticToolbox-3.1.1-macos14-arm64-preview.zip'),'macos')
        for name in ('ptb-release.json','SHA256SUMS','source.zip','PhoneticToolbox_v2.1.4.exe'):
            self.assertIsNone(github_asset_kind(repo,'v3.1.2',name))
        ime='Nephelium/phonetic-ipa-ime'
        for name in ('PhoneticIPA-Windows-0.1.1-obsolete.zip','PhoneticIPA-Android-0.1.7.apk','PhoneticIPA-iOS-0.1.7-unsigned.ipa'):
            self.assertEqual(github_asset_kind(ime,'v0.1.1',name),'ime')
        self.assertIsNone(github_asset_kind(ime,'v0.1.1','PhoneticIPA-Windows-installer-fix-r2.zip'))

    def test_release_pagination_and_both_repositories(self):
        seen=[]
        release={'published_at':self.first,'tag_name':'v3.1.2','assets':[]}
        def fetch(url):
            seen.append(url)
            if 'PhoneticToolbox/' in url and '&page=1' in url:return [release]*100
            return []
        self.assertEqual(github_download_assets(fetch),[])
        self.assertEqual(len(seen),4)
        self.assertTrue(any('page=2' in url for url in seen))
        with self.assertRaises(ValueError):github_download_assets(lambda url:{'message':'API error'})

    def test_initial_unknown_time_and_observed_increment_preserve_history(self):
        ledger=merge_github_downloads(None,[self.asset()],self.first,self.counts)
        self.assertEqual(ledger['totals']['installer'],5)
        self.assertEqual(ledger['untimed']['installer'],5)
        stamp=int(__import__('datetime').datetime.fromisoformat(self.first).timestamp())
        history=[[stamp-60,10,537,2,42,69,111],[stamp,10,537,2,None,69,111]]
        first_points=combined_download_history(history,ledger)
        self.assertEqual(first_points[0],history[0])
        self.assertEqual(first_points[-1][2],542)
        second=merge_github_downloads(ledger,[self.asset(count=8)],self.later,self.counts)
        self.assertEqual(second['totals']['installer'],8)
        self.assertEqual(second['untimed']['installer'],5)
        points=combined_download_history(history,second)
        self.assertEqual(points[:2],first_points)
        self.assertEqual(points[-1][2],545)
        self.assertEqual(ledger['totals']['installer'],5)  # Input stays immutable.

    def test_existing_increment_history_is_upgraded_once_to_observed_totals(self):
        ledger=merge_github_downloads(None,[self.asset()],self.first,self.counts)
        ledger.pop('historyBasis')
        ledger['history'][0][1]-=5
        self.assertEqual(combined_download_history([],ledger)[0][2],542)
        upgraded=merge_github_downloads(ledger,[self.asset(count=7)],self.later,self.counts)
        self.assertEqual(upgraded['history'][0][1],5)
        self.assertEqual(upgraded['history'][-1][1],7)
        twice=merge_github_downloads(upgraded,[self.asset(count=7)],self.later,self.counts)
        self.assertEqual(twice['history'],upgraded['history'])

    def test_duplicate_samples_decrease_and_deleted_asset_never_erase_counts(self):
        first=merge_github_downloads(None,[self.asset()],self.first,self.counts)
        for assets in ([self.asset()], [self.asset(count=2)], []):
            result=merge_github_downloads(first,assets,self.later,self.counts)
            self.assertEqual(result['totals']['installer'],5)
        decreased=merge_github_downloads(first,[self.asset(count=2)],self.later,self.counts)
        result=merge_github_downloads(decreased,[self.asset(count=6)],self.later,self.counts)
        self.assertEqual(result['totals']['installer'],6)

    def test_new_asset_after_observation_is_known_but_old_discovery_is_untimed(self):
        ledger=merge_github_downloads(None,[],self.first,self.counts)
        later=[self.asset(key='repo/new',count=3,created='2026-10-30T00:01:00Z'),self.asset(key='repo/old',count=4)]
        result=merge_github_downloads(ledger,later,self.later,self.counts)
        self.assertEqual(result['totals']['installer'],7)
        self.assertEqual(result['untimed']['installer'],4)

    def test_cutoff_excludes_unprovable_preperiod_counts_but_keeps_future_delta(self):
        old=self.asset(count=9,created='2026-10-11T15:00:00Z')
        first=merge_github_downloads(None,[old],self.first,self.counts)
        self.assertEqual(first['totals']['installer'],0)
        old['count']=11
        later=merge_github_downloads(first,[old],self.later,self.counts)
        self.assertEqual(later['totals']['installer'],2)
        self.assertEqual(later['untimed']['installer'],0)

    def test_invalid_snapshot_is_rejected_without_partial_credit(self):
        first=merge_github_downloads(None,[self.asset()],self.first,self.counts)
        for assets in ([self.asset(count=-1)], [self.asset(),self.asset()], [self.asset(created='2027-01-01T00:00:00Z')]):
            with self.assertRaises(ValueError):merge_github_downloads(first,assets,self.later,self.counts)
            self.assertEqual(first['totals']['installer'],5)

    def test_collector_failure_preserves_real_totals_and_sampling_timestamp(self):
        scratch=Path(__file__).resolve().parents[2]/'output/validation/website/github-downloads-20261030/scratch'
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='unit-',dir=scratch) as tmp:
            root=Path(tmp);state=root/'state.json';public=root/'public.json'
            with patch('collect_stats.now',return_value=self.first):
                first=collect(root,state,public,fetch_downloads=lambda:[self.asset()])
            def fail():raise OSError('synthetic offline')
            with patch('collect_stats.now',return_value=self.later):
                second=collect(root,state,public,fetch_downloads=fail)
            self.assertEqual(second['downloads'],first['downloads'])
            self.assertEqual(second['downloads']['total'],5)
            self.assertEqual(second['downloads']['untimed']['total'],5)
            self.assertEqual(json.loads(state.read_text())['githubDownloadsError'],'OSError')

    def test_missing_update_zip_backfill_has_real_times_and_rotation_deduplication(self):
        scratch=Path(__file__).resolve().parents[2]/'output/validation/website/github-downloads-20261030/scratch'
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='zip-unit-',dir=scratch) as tmp:
            root=Path(tmp);state=root/'state.json';public=root/'public.json'
            start=int(__import__('datetime').datetime.fromisoformat(self.first).timestamp())
            history=[[start-120,3,10,0,42,2,1],[start+120,3,10,0,None,2,1]]
            state.write_text(json.dumps(dict(schema=1,startedAt=self.first,counts=dict(page=3,portable=4,installer=6,macos=2,ime=1,web=0),history=history,offsets={},invalidLines=0)))
            def line(time,status=200,agent='PhoneticToolbox-Updater/1',version='3.1.2'):
                return f'192.0.2.1 - - [30/Oct/2026:00:{time} +0000] "GET /releases/windows-x64/{version}/PhoneticToolbox-{version}-windows-x64-portable.zip HTTP/1.1" {status} 100 "-" "{agent}"\n'
            log=line('01:00')+line('01:01',206)+line('01:02',agent='PTB-Website-Verify')+line('01:03',version='2.1.4')
            (root/'access.log.1').write_text(log)
            with gzip.open(root/'access.log.1.gz','wt') as f:f.write(log)
            with patch('collect_stats.now',return_value=self.later):result=collect(root,state,public)
            self.assertEqual(result['downloads']['windows'],11)
            saved=json.loads(state.read_text())
            self.assertEqual(saved['updateZipEvents'],[start+60])
            self.assertEqual(saved['updateZipUnverifiableRanges'],1)
            by_time={p[0]:p for p in saved['history']}
            self.assertEqual(by_time[history[0][0]][2],10)
            self.assertEqual(by_time[history[1][0]][2],11)
            with patch('collect_stats.now',return_value=self.later):self.assertEqual(collect(root,state,public)['downloads']['windows'],11)
            self.assertNotIn('192.0.2.1',state.read_text())

    def test_voxfigura_web_uses_and_github_stars_history(self):
        with tempfile.TemporaryDirectory(prefix='ptb-vf-web-stars-') as tmp:
            root = Path(tmp); state = root / 'state.json'; public = root / 'public.json'
            state.write_text(json.dumps(dict(
                schema=1, startedAt='2026-10-12T10:23:30+00:00',
                counts=dict(page=10, portable=1, installer=1, vf_page=5, vf_dl=2),
                offsets={}, invalidLines=0, history=[],
                voxfiguraHistory=[[1796550000, 5, 2]],
                voxfiguraBackfill={'completedAt': '2026-12-06T00:00:00+00:00'}
            )))
            lines = (
                '198.51.100.2 - - [06/Dec/2026:20:01:00 +0800] "GET /voxfigura/app/ HTTP/1.1" 200 1200 "-" "Mozilla/5.0"\n'
                '198.51.100.2 - - [06/Dec/2026:20:02:00 +0800] "GET /voxfigura/app/index.html HTTP/1.1" 200 1200 "-" "Mozilla/5.0"\n'
                '198.51.100.2 - - [06/Dec/2026:20:03:00 +0800] "GET /voxfigura/app/ HTTP/1.1" 304 0 "-" "Mozilla/5.0"\n'
                '198.51.100.2 - - [06/Dec/2026:20:04:00 +0800] "GET /voxfigura/app/ HTTP/1.1" 200 1200 "-" "Googlebot/2.1"\n'
            )
            (root / 'access.log').write_text(lines, encoding='utf-8')
            with patch('collect_stats.now', return_value='2026-12-06T12:10:00+00:00'):
                first = collect(root, state, public, fetch_stars=lambda: 52, fetch_vf_stars=lambda: 53)
            self.assertEqual(first['voxfigura']['webUses'], 2)
            self.assertEqual(first['voxfigura']['github']['count'], 53)
            vf_hist = json.loads((root / 'voxfigura-stats-history.json').read_text('utf-8'))
            self.assertEqual(vf_hist['columns'], ['timestamp', 'pageViews', 'downloads', 'webUses', 'githubStars'])
            self.assertEqual(vf_hist['points'][-1][1:], [5, 2, 2, 53])
            with (root / 'access.log').open('a', encoding='utf-8') as f:
                f.write('198.51.100.2 - - [06/Dec/2026:20:11:00 +0800] "GET /voxfigura/app/ HTTP/1.1" 200 1200 "-" "Mozilla/5.0"\n')
            with patch('collect_stats.now', return_value='2026-12-06T12:12:00+00:00'):
                second = collect(root, state, public, fetch_stars=lambda: 52, fetch_vf_stars=lambda: 99)
            self.assertEqual(second['voxfigura']['webUses'], 3)
            self.assertEqual(second['voxfigura']['github']['count'], 53)

    def test_voxfigura_continuous_alignment_and_no_sawtooth_drops(self):
        from collect_stats import align_voxfigura_history, combined_voxfigura_history
        state = {
            'schema': 1,
            'history': [
                [1795880220, 100, 10, 5, 40],
                [1795975000, 120, 12, 6, None],
                [1796100500, 140, 14, 7, 45],
                [1796426000, 200, 20, 10, None],
            ],
            'voxfiguraHistory': [
                [1795880224, 0, 1, None, None],
                [1796100294, None, None, 1, None],
                [1796100866, 10, 4, None, 52],
                [1796430586, None, None, 5, None],
            ],
        }
        with patch('collect_stats.now', return_value='2026-12-06T13:55:00+00:00'):
            align_voxfigura_history(state, 1796565300)
        ledger = {'vfHistory': [[1796426000, 169, 4], [1796430586, 169, 4]]}
        combined = combined_voxfigura_history(state['voxfiguraHistory'], ledger)
        views = [p[1] for p in combined if p[1] is not None]
        dls = [p[2] for p in combined if p[2] is not None]
        webs = [p[3] for p in combined if p[3] is not None]
        stars = [(p[0], p[4]) for p in combined if p[4] is not None]
        self.assertEqual(views[0], 10)
        self.assertEqual(views, sorted(views))
        self.assertEqual(dls, sorted(dls))
        self.assertEqual(dls[-1], 173)
        self.assertEqual(webs, sorted(webs))
        self.assertEqual(stars, [(1796100866, 52)])
        # Verify continuous projection onto server history timestamps
        by_ts = {p[0]: p for p in combined}
        self.assertNotIn(1795880224, by_ts)
        self.assertNotIn(1795975000, by_ts)
        self.assertEqual(dls[0], 173)
        self.assertEqual(by_ts[1796426000][1], 10)
        self.assertEqual(by_ts[1796426000][2], 173)
        self.assertEqual(by_ts[1796426000][3], 1)
        # Ensure standalone combined_voxfigura_history ignores None domestic counts without drop
        raw = combined_voxfigura_history([[1796430551, 21, 4, None, None], [1796430586, None, None, 5, None], [1796430600, None, None, 6, None]], ledger)
        self.assertEqual([p[2] for p in raw if p[2] is not None], [173, 173, 173])
        self.assertIsNone({p[0]: p for p in raw}[1796430600][2])

    def test_voxfigura_star_timestamps_backfill(self):
        from collect_stats import backfill_vf_stars
        state = {
            'schema': 1,
            'history': [
                [1795700000, 90, 8, 4, 38],
                [1795900000, 110, 11, 5, 42],
                [1796564000, 300, 30, 12, None],
            ],
            'voxfiguraHistory': [
                [1795880224, None, 1, None, None],
                [1796100866, 10, 4, 1, None],
                [1796564113, 157, 20, 94, 5],
            ],
        }
        star_stamps = [1795800000, 1795850000, 1795950000, 1796200000, 1796500000]
        with patch('collect_stats.now', return_value='2026-12-06T14:10:00+00:00'):
            backfill_vf_stars(state, star_stamps, 1796565000)
        by_ts = {p[0]: p for p in state['voxfiguraHistory']}
        # Before first star (1795700000): excluded as pre-earliest
        self.assertNotIn(1795700000, by_ts)
        # First star imported continuously onto star & server history timeline
        self.assertEqual(by_ts[1795800000][4], 1)
        self.assertEqual(by_ts[1795900000][4], 2)
        self.assertEqual(by_ts[1795900000][2], 1)
        self.assertEqual(by_ts[1796100866][4], 3)
        self.assertEqual(by_ts[1796564000][4], 5)
        self.assertEqual(by_ts[1796564000][1:4], [10, 4, 1])
        self.assertEqual(by_ts[1796564113][4], 5)
        # Idempotent second call leaves data unchanged
        snap = json.loads(json.dumps(state['voxfiguraHistory']))
        with patch('collect_stats.now', return_value='2026-12-06T14:11:00+00:00'):
            backfill_vf_stars(state, [1795750000], 1796565100)
        self.assertEqual(state['voxfiguraHistory'], snap)


if __name__ == '__main__': unittest.main()
