"""Inspect documented single-entity outlines for real terminal source-city nodes.

Stage one acquires unchanged raw bytes and prepares native-coordinate differences
for review. It never modifies a runtime, canonical identities or associations.
Fine outlines are proposed only for district-layer display fallbacks, after an
explicit later decision. No joining, snapping, clipping or nearest assignment.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys

from normalize_geolinguistics_datav import components, normalize_geometry, statistics
from package_geolinguistics_data import DATA_FILES
from prepare_geolinguistics_datav import Acquisition, BASE, atomic, digest, encoded, now, receipt_path, tree_index


def checked(path, sha):
    for item in (path, *path.parents):
        if item.is_symlink() or item.exists() and getattr(item.lstat(), 'st_file_attributes', 0) & 0x400:
            raise ValueError('Linked input/output rejected: ' + str(path))
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError('Frozen SHA mismatch: ' + str(path))
    return raw


def terminal_cities(nodes):
    parents = {node['parent'] for node in nodes.values()}
    return [copy.deepcopy(node) for code, node in sorted(nodes.items()) if node['level'] == 'city' and code not in parents]


def identity(properties, node, nodes):
    parent = properties.get('parent')
    parent_code = parent.get('adcode') if isinstance(parent, dict) else parent
    actual = {'adcode': properties.get('adcode'), 'name': properties.get('name'),
              'level': properties.get('level'), 'parent': parent_code,
              'childrenNum': properties.get('childrenNum'), 'acroutes': properties.get('acroutes')}
    chain, current = [], node['parent']
    while current is not None:
        chain.append(current)
        current = nodes[current]['parent']
    expected = {key: node[key] for key in ('adcode', 'name', 'level', 'parent')}
    expected.update(childrenNum=0, acroutes=chain[::-1])
    return {'matches': actual == expected, 'expected': expected, 'actual': actual,
            'differences': [key for key in expected if actual[key] != expected[key]]}


def part_correspondence(coarse, fine):
    """Positive-area overlap evidence only; no nearest/tolerance matching."""
    from shapely.geometry import Polygon
    old_parts = [g for g in components(coarse) if g.geom_type == 'Polygon']
    new_parts = [g for g in components(fine) if g.geom_type == 'Polygon']
    old_holes = [(i, j, Polygon(ring)) for i, part in enumerate(old_parts) for j, ring in enumerate(part.interiors)]
    new_holes = [(i, j, Polygon(ring)) for i, part in enumerate(new_parts) for j, ring in enumerate(part.interiors)]
    part_rows, new_represented = [], set()
    for i, part in enumerate(old_parts):
        hits = [{'finePart': j, 'intersectionAreaNativeSquared': part.intersection(other).area}
                for j, other in enumerate(new_parts) if part.intersects(other)]
        hits = [hit for hit in hits if hit['intersectionAreaNativeSquared'] > 0]
        new_represented.update(hit['finePart'] for hit in hits)
        part_rows.append({'coarsePart': i, 'before': statistics(part), 'fineOverlaps': hits,
                          'coarseAreaRepresentedFraction': sum(hit['intersectionAreaNativeSquared'] for hit in hits) / part.area if part.area else None})
    hole_rows = []
    for part_index, hole_index, hole in old_holes:
        overlaps = [{'finePart': i, 'fineHole': j, 'intersectionAreaNativeSquared': hole.intersection(other).area}
                    for i, j, other in new_holes if hole.intersects(other)]
        overlaps = [hit for hit in overlaps if hit['intersectionAreaNativeSquared'] > 0]
        hole_rows.append({'coarsePart': part_index, 'coarseHole': hole_index, 'before': statistics(hole),
                          'fineHoleOverlaps': overlaps, 'filledByFineAreaNativeSquared': hole.intersection(fine).area})
    return {'method': 'Strictly positive area intersection between original polygon/hole members; no nearest or geometry modification',
            'coarseParts': part_rows, 'coarsePartsWithoutFineOverlap': [r['coarsePart'] for r in part_rows if not r['fineOverlaps']],
            'finePartsWithoutCoarseOverlap': [{'finePart': i, 'statistics': statistics(part)} for i, part in enumerate(new_parts) if i not in new_represented],
            'coarseHoles': hole_rows, 'coarseHolesWithoutFineHoleOverlap': [{'coarsePart': r['coarsePart'], 'coarseHole': r['coarseHole']} for r in hole_rows if not r['fineHoleOverlaps']],
            'interpretation': 'Overlap proves representation evidence only, not complete retention or surveyed accuracy. Missing, separate or shifted members require explicit review.'}


def inspect_feature(node, nodes, coarse_feature, fine_data):
    from shapely.geometry import shape
    from shapely.errors import GEOSException
    if fine_data.get('type') != 'FeatureCollection' or len(fine_data.get('features', [])) != 1:
        return {'adcode': node['adcode'], 'status': 'pending-feature-count', 'featureCount': len(fine_data.get('features', []))}, None, []
    feature = fine_data['features'][0]
    match = identity(feature.get('properties') or {}, node, nodes)
    result = {'adcode': node['adcode'], 'name': node['name'], 'identity': match,
              'fineSourceProperties': feature.get('properties'), 'coarseSource': coarse_feature['ptbCandidateSource'],
              'coordinateStage': 'source-native; no inverse applied in this inspection', 'runtimeAdopted': False}
    if not match['matches']:
        return result | {'status': 'pending-identity-mismatch'}, None, []
    try:
        mapped, repair, collapsed = normalize_geometry(feature['geometry'])
        result['fineGeometryNormalization'] = repair
        if mapped is None:
            return result | {'status': 'pending-no-valid-area'}, None, collapsed
        coarse, fine = shape(coarse_feature['geometry']), shape(mapped)
        if fine.is_empty or not fine.is_valid:
            return result | {'status': 'pending-invalid-or-empty'}, None, collapsed
        correspondence = part_correspondence(coarse, fine)
        old, new = statistics(coarse), statistics(fine)
        result.update(before=old, after=new, components=correspondence,
                      difference={'addedAreaNativeSquared': fine.difference(coarse).area,
                                  'removedAreaNativeSquared': coarse.difference(fine).area,
                                  'symmetricDifferenceAreaNativeSquared': coarse.symmetric_difference(fine).area,
                                  'hausdorffDistanceNativeDegreesDiagnosticOnly': coarse.hausdorff_distance(fine),
                                  'boundsDelta': [b-a for a, b in zip(coarse.bounds, fine.bounds)],
                                  'exactCoordinateGeometryEqual': feature['geometry'] == coarse_feature['geometry'],
                                  'topologicallyEqual': coarse.equals(fine)},
                      finerCoordinateCount=new['coordinateVerticesIncludingRingClosures'] > old['coordinateVerticesIncludingRingClosures'])
        result['finerGeometricDetailEvidence'] = result['finerCoordinateCount'] and not result['difference']['topologicallyEqual']
        flags = []
        if collapsed:
            flags.append('normalized-collapsed-components')
        if correspondence['coarsePartsWithoutFineOverlap']:
            flags.append('coarse-parts-without-fine-overlap')
        if correspondence['finePartsWithoutCoarseOverlap']:
            flags.append('new-disjoint-parts')
        if correspondence['coarseHolesWithoutFineHoleOverlap']:
            flags.append('coarse-holes-without-fine-hole-overlap')
        if not result['finerCoordinateCount']:
            flags.append('not-more-coordinate-positions')
        elif result['difference']['topologicallyEqual']:
            flags.append('only-coordinate-densification-no-new-geometric-detail')
        result['reviewFlags'] = flags
        result['status'] = 'finer-complete-overlap-evidence-awaiting-review' if not flags else 'pending-source-difference-review'
        result['selectionBoundary'] = 'No automatic adoption. More vertices and member overlap do not certify all geographic details or effective-year agreement.'
        return result, {'type': 'FeatureCollection', 'features': [copy.deepcopy(feature) | {'geometry': mapped}]}, collapsed
    except (ValueError, TypeError, KeyError, GEOSException) as error:
        return result | {'status': 'pending-geometry-error', 'error': type(error).__name__ + ': ' + str(error)}, None, []


def inspect(raw_base, normalized, runtime, output, expected_base_sha, expected_normalized_sha, seed=None, seed_sha=None, seed_receipt=None, seed_receipt_sha=None):
    if any(output == source or source in output.parents for source in (raw_base, normalized, runtime)):
        raise ValueError('Inspection output must be outside every input directory')
    manifest_raw = checked(runtime / 'data-manifest.json', expected_base_sha)
    manifest = json.loads(manifest_raw)
    if {row['path'] for row in manifest['files']} != set(DATA_FILES):
        raise ValueError('Expected the frozen16 runtime contract')
    for row in manifest['files']:
        checked(runtime / row['path'], row['sha256'])
    normalized_manifest = json.loads(checked(normalized / 'manifest.json', expected_normalized_sha))
    for name, sha in normalized_manifest['files'].items():
        checked(normalized / name, sha)
    raw_inventory = json.loads((raw_base / 'source-inventory.json').read_bytes())
    if raw_inventory['rawSourceSetSha256'] != normalized_manifest['rawSourceSetSha256']:
        raise ValueError('Raw and normalized source identities differ')
    for row in raw_inventory['files']:
        if row.get('status') == 200:
            checked(raw_base / row['name'], row['sha256'])
    raw_nodes = tree_index(json.loads((raw_base / 'all.json').read_bytes()))
    nodes = tree_index(json.loads((normalized / 'tree-index.json').read_bytes())['nodes'])
    fields = ('adcode', 'name', 'level', 'parent')
    if {code: {k: n[k] for k in fields} for code, n in nodes.items()} != {code: {k: n[k] for k in fields} for code, n in raw_nodes.items()}:
        raise ValueError('Canonical and original official tree identities differ')
    selected = terminal_cities(nodes)
    if len(selected) != 34:
        raise ValueError('This frozen source must have34 real terminal source-city entities')
    if output.exists() and not (output / 'inspection-manifest.json').exists():
        raise ValueError('Existing output has no owned inspection manifest; use a fresh path')
    for path in (output, *output.parents):
        if path.is_symlink() or path.exists() and getattr(path.lstat(), 'st_file_attributes', 0) & 0x400:
            raise ValueError('Linked output rejected')
    output.mkdir(parents=True, exist_ok=True)
    plan = {'schema': 'ptb-datav-display-refinement-inspection/1', 'stage': 'raw-native-inspection-only',
            'baseManifestSha256': expected_base_sha, 'normalizedManifestSha256': expected_normalized_sha,
            'treeSha256': digest((raw_base / 'all.json').read_bytes()), 'rawSourceSetSha256': raw_inventory['rawSourceSetSha256'],
            'entities': selected, 'fineSourceUrls': [BASE + str(n['adcode']) + '.json' for n in selected],
            'scope': 'Finest district fallback display only; no runtime, canonical map-index, city/province geometry or research changes',
            'upstreamPageVersionTime': '2021.5', 'automaticAdoption': False}
    existing = output / 'inspection-manifest.json'
    if existing.exists() and json.loads(existing.read_bytes()) != plan:
        raise ValueError('Inspection input plan changed; use a new isolated candidate')
    atomic(existing, encoded(plan))
    acquisition = Acquisition(output / 'input', timeout=25, attempts=3, delay=.35)
    if seed is not None:
        raw = checked(seed, seed_sha);receipt_raw = checked(seed_receipt, seed_receipt_sha)
        source = json.loads(receipt_raw)
        if source['url'] != BASE + '419001.json' or source['sha256'] != seed_sha or source['bytes'] != len(raw):
            raise ValueError('Existing Jiyuan probe receipt does not match pinned official bytes')
        if not acquisition.cached('419001.json'):
            atomic(output / 'input/419001.json', raw)
            atomic(receipt_path(output / 'input', '419001.json'), encoded({'url': source['url'], 'name': '419001.json', 'version': 'areas_v3',
                'status': 200, 'bytes': len(raw), 'sha256': seed_sha, 'reuse': True, 'seedReceiptSha256': seed_receipt_sha,
                'seedReceipt': source, 'copiedAt': now()}))
    receipts = acquisition.batch([str(n['adcode']) + '.json' for n in selected])
    coarse = {f['properties']['adcode']: f for f in json.loads((normalized / 'city.geojson').read_bytes())['features']}
    runtime_index = {int(row['code']): row for row in json.loads((runtime / 'map-index.json').read_bytes())}
    reports = []
    for node in selected:
        code = node['adcode'];name = str(code) + '.json'
        receipt = acquisition.cached(name)
        if runtime_index[code]['sourceGeometry'] != coarse[code]['ptbCandidateSource'] or runtime_index[code]['level'] != node['level']:
            raise ValueError('Frozen canonical source identity differs for leaf: ' + str(code))
        if receipt is None or receipt.get('status') != 200:
            row = {'adcode': code, 'name': node['name'], 'status': 'pending-unavailable', 'receipt': receipt}
        else:
            raw = checked(output / 'input' / name, receipt['sha256'])
            row, geometry, collapsed = inspect_feature(node, nodes, coarse[code], json.loads(raw))
            row['receipt'] = receipt
            if geometry is not None:
                atomic(output / 'inspection-native' / name, encoded(geometry))
            if collapsed:
                atomic(output / 'collapsed-native' / name, encoded(collapsed))
        atomic(output / 'differences' / name, encoded(row));reports.append(row)
    inventory = {'schema': 'ptb-datav-display-fine-source-inventory/1', 'baseManifestSha256': expected_base_sha,
                 'sourceSetSha256': digest(json.dumps([{'name': r['name'], 'status': r.get('status'), 'sha256': r.get('sha256')} for r in receipts], sort_keys=True, separators=(',', ':')).encode()),
                 'files': receipts, 'newNetworkAttemptsThisRun': acquisition.network_attempts, 'maximumConcurrentGets': 2,
                 'requestTimeoutSeconds': 25, 'maximumAttemptsPerFile': 3, 'publicRuntimeUpdated': False}
    atomic(output / 'source-inventory.json', encoded(inventory))
    report = {'status': 'stage1-inspected-not-adopted', 'baseManifestSha256': expected_base_sha,
              'sourceSetSha256': inventory['sourceSetSha256'], 'entities': len(selected), 'sourceStatusCounts': dict(Counter(str(r.get('status')) for r in receipts)),
              'inspectionStatusCounts': dict(Counter(r['status'] for r in reports)), 'newNetworkAttemptsThisRun': acquisition.network_attempts,
              'totalSuccessfulRawBytes': sum(r.get('bytes', 0) for r in receipts if r.get('status') == 200),
              'rows': reports, 'runtimeGenerated': False, 'dataCoordinatesTransformed': False,
              'selectionDecision': 'Await root review of exact member/hole differences and adoption conditions before generating a new runtime.',
              'limitations': ['Source page label2021.5 is not effective-year or datum certification.',
                              'Finer source geometry can still disagree at shared boundaries; no topology correction or surveyed-border claim.',
                              'Positive member intersection cannot prove all island edges are retained; missing/separate members and large source differences require review.'],
              'producerSha256': digest(Path(__file__).read_bytes())}
    # The original17 frozen files and all65 successful old raw files remain exact.
    checked(runtime / 'data-manifest.json', expected_base_sha)
    for row in manifest['files']:
        checked(runtime / row['path'], row['sha256'])
    for row in raw_inventory['files']:
        if row.get('status') == 200:
            checked(raw_base / row['name'], row['sha256'])
    report['frozenRuntimeAndOriginalRawUnchanged'] = True
    atomic(output / 'report.json', encoded(report))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw-base', 'normalized', 'runtime', 'output', 'shapely-path'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--expected-base-sha256', required=True)
    parser.add_argument('--expected-normalized-sha256', required=True)
    parser.add_argument('--seed', type=Path)
    parser.add_argument('--seed-sha256')
    parser.add_argument('--seed-receipt', type=Path)
    parser.add_argument('--seed-receipt-sha256')
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(args.normalized.resolve().parent) or args.output.resolve() in (args.raw_base.resolve(), args.normalized.resolve(), args.runtime.resolve()):
        parser.error('Use a new independent candidate directory inside the isolated DataV workspace')
    sys.path.insert(0, str(args.shapely_path.resolve()))
    result = inspect(args.raw_base.resolve(), args.normalized.resolve(), args.runtime.resolve(), args.output.resolve(),
                     args.expected_base_sha256, args.expected_normalized_sha256, args.seed, args.seed_sha256, args.seed_receipt, args.seed_receipt_sha256)
    print(json.dumps({k: v for k, v in result.items() if k != 'rows'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
