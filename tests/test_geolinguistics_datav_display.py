"""Native display-refinement inspection; no runtime, network or research writes."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('datav_display',ROOT/'scripts/refine_geolinguistics_datav_display.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

def nodes():
    values=[{'adcode':100000,'level':'country','name':'中国','parent':None},
            {'adcode':410000,'level':'province','name':'河南省','parent':100000},
            {'adcode':419001,'level':'city','name':'济源市','parent':410000},
            {'adcode':410100,'level':'city','name':'郑州市','parent':410000},
            {'adcode':410102,'level':'district','name':'中原区','parent':410100}]
    return {n['adcode']:n for n in values}

def polygon(x=0,y=0,size=1):
    return {'type':'Polygon','coordinates':[[[x,y],[x+size,y],[x+size,y+size],[x,y+size],[x,y]]]}

def coarse(geometry=None):
    return {'type':'Feature','properties':{'adcode':419001},'geometry':geometry or polygon(),
            'ptbCandidateSource':{'file':'100000_full_city.json','feature':211,'rawSha256':'coarse'}}

def single(geometry=None):
    return {'type':'FeatureCollection','features':[{'type':'Feature','properties':{
        'adcode':419001,'name':'济源市','level':'city','parent':{'adcode':410000},'childrenNum':0,'acroutes':[100000,410000]},
        'geometry':geometry or polygon()}]}

def detailed():
    return {'type':'Polygon','coordinates':[[[0,0],[1,0],[1.1,.5],[1,1],[0,1],[0,0]]]}

class DisplayRefinement(unittest.TestCase):
    def inspect(self,before,fine):
        n=nodes();return module.inspect_feature(n[419001],n,before,fine)

    def test_selects_only_real_terminal_city_nodes_without_inventing_a_county(self):
        self.assertEqual(module.terminal_cities(nodes()),[nodes()[419001]])

    def test_complete_identity_requires_exact_code_name_level_parent_route_and_leaf(self):
        n=nodes();properties=single()['features'][0]['properties']
        self.assertTrue(module.identity(properties,n[419001],n)['matches'])
        for field,value in [('adcode','419001'),('name','济源'),('level','district'),('parent',{'adcode':410100}),('childrenNum',1),('acroutes',[100000,410100])]:
            changed=copy.deepcopy(properties);changed[field]=value
            self.assertFalse(module.identity(changed,n[419001],n)['matches'],field)
        del properties['parent'];self.assertFalse(module.identity(properties,n[419001],n)['matches'])

    def test_multi_feature_response_is_pending_instead_of_merged(self):
        fine=single();fine['features'].append(copy.deepcopy(fine['features'][0]))
        audit,geometry,_=self.inspect(coarse(),fine)
        self.assertEqual(audit['status'],'pending-feature-count');self.assertIsNone(geometry)

    def test_finer_outline_with_all_islands_remains_review_only_and_native(self):
        before={'type':'MultiPolygon','coordinates':[polygon()['coordinates'],polygon(5)['coordinates']]}
        fine={'type':'MultiPolygon','coordinates':[detailed()['coordinates'],polygon(5)['coordinates']]}
        raw=single(fine);original=copy.deepcopy(raw)
        audit,geometry,collapsed=self.inspect(coarse(before),raw)
        self.assertEqual(audit['status'],'finer-complete-overlap-evidence-awaiting-review')
        self.assertEqual(audit['before']['polygonParts'],2);self.assertEqual(audit['after']['polygonParts'],2)
        self.assertEqual(audit['components']['coarsePartsWithoutFineOverlap'],[])
        self.assertEqual(geometry['features'][0]['geometry'],fine);self.assertFalse(audit['runtimeAdopted'])
        self.assertEqual(raw,original);self.assertEqual(collapsed,[])

    def test_missing_offshore_component_is_pending_even_if_mainland_has_more_vertices(self):
        before={'type':'MultiPolygon','coordinates':[polygon()['coordinates'],polygon(5)['coordinates']]}
        # More positions do not make disappearance of another island acceptable.
        fine=detailed();fine['coordinates'][0].insert(1,[.2,0]);fine['coordinates'][0].insert(2,[.4,0]);fine['coordinates'][0].insert(3,[.6,0]);fine['coordinates'][0].insert(4,[.8,0]);fine['coordinates'][0].insert(5,[.9,0])
        audit,_,_=self.inspect(coarse(before),single(fine))
        self.assertTrue(audit['finerCoordinateCount']);self.assertIn('coarse-parts-without-fine-overlap',audit['reviewFlags'])
        self.assertEqual(audit['components']['coarsePartsWithoutFineOverlap'],[1])
        self.assertEqual(audit['status'],'pending-source-difference-review')

    def test_removed_hole_is_explicitly_audited_and_pending(self):
        before=polygon(size=3);before['coordinates'].append(polygon(1,1)['coordinates'][0][::-1])
        audit,_,_=self.inspect(coarse(before),single(polygon(size=3)))
        self.assertEqual(audit['before']['holes'],1);self.assertEqual(audit['after']['holes'],0)
        self.assertIn('coarse-holes-without-fine-hole-overlap',audit['reviewFlags'])
        self.assertGreater(audit['components']['coarseHoles'][0]['filledByFineAreaNativeSquared'],0)

    def test_collinear_densification_is_not_new_geometric_detail(self):
        fine=polygon();fine['coordinates'][0].insert(1,[.5,0])
        audit,_,_=self.inspect(coarse(),single(fine))
        self.assertTrue(audit['finerCoordinateCount']);self.assertFalse(audit['finerGeometricDetailEvidence'])
        self.assertIn('only-coordinate-densification-no-new-geometric-detail',audit['reviewFlags'])

    def test_invalid_source_uses_existing_structure_repair_with_complete_new_vertex_audit(self):
        bowtie={'type':'Polygon','coordinates':[[[0,0],[1,1],[0,1],[1,0],[0,0]]]}
        raw=single(bowtie);snapshot=copy.deepcopy(raw)
        audit,geometry,_=self.inspect(coarse(),raw)
        self.assertFalse(audit['fineGeometryNormalization']['before']['valid'])
        self.assertTrue(audit['fineGeometryNormalization']['after']['valid'])
        self.assertIn('structure',audit['fineGeometryNormalization']['method'])
        self.assertTrue(audit['fineGeometryNormalization']['addedVertices'])
        self.assertIsNotNone(geometry);self.assertEqual(raw,snapshot);self.assertFalse(audit['runtimeAdopted'])

    def test_disjoint_parts_are_not_assigned_by_nearest_distance(self):
        from shapely.geometry import shape
        evidence=module.part_correspondence(shape(polygon()),shape(polygon(1.0000000001)))
        self.assertEqual(evidence['coarsePartsWithoutFineOverlap'],[0]);self.assertEqual(len(evidence['finePartsWithoutCoarseOverlap']),1)

    def test_output_inside_raw_is_rejected_before_any_read_or_write(self):
        with self.assertRaisesRegex(ValueError,'outside every input'):
            module.inspect(Path('raw'),Path('normalized'),Path('runtime'),Path('raw/sub'),'', '')

if __name__=='__main__':unittest.main()
