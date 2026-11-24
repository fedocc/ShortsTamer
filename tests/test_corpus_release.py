import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from corpus_release import add_common_fields, file_digest, iter_documents
from episode_unit_policy import annotate_plot, annotate_subtitle
from evaluation_dataset import check_group_separation, iter_queries


class ReleaseTests(unittest.TestCase):
    def fixture(self,directory):
        path=directory/'fragments.jsonl.gz'
        rows=[{'document_id':'good','release_id':'r','record_type':'subtitle_fragment','target_id':'ttB','text':'Исходная реплика','retrieval_eligible':True},
              {'document_id':'bad','release_id':'r','record_type':'subtitle_fragment','target_id':'ttB','text':'лнпрх','retrieval_eligible':False}]
        with gzip.open(path,'wt') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        (directory/'manifest.json').write_text(json.dumps({'status':'validated','release_id':'r','files':[{'path':path.name,'record_type':'subtitle_fragment','rows':2,'sha256':file_digest(path)}]}))

    def test_unreadable_rows_are_preserved_and_can_be_inspected_explicitly(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);self.fixture(p)
            self.assertEqual([r['document_id'] for r in iter_documents(p)],['good'])
            self.assertEqual([r['document_id'] for r in iter_documents(p,include_ineligible=True)],['good','bad'])

    def test_changed_release_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);self.fixture(p)
            with (p/'fragments.jsonl.gz').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):list(iter_documents(p))

    def test_group_target_does_not_become_part_one(self):
        row={'media_id':'ttPart1','unit_target_id':'episode-group:show:story','text':'A','dialogue_text':'B','title_type':'tvEpisode'}
        result=add_common_fields(row,'r','subtitle_fragment')
        self.assertEqual(result['target_scope'],'episode_group')
        self.assertEqual(result['retrieval_text'],'B');self.assertEqual(row['text'],'A')

    def test_movie_correction_preserves_old_year_and_is_not_episode_supervision(self):
        config=json.loads((ROOT/'data/manifests/corpus-source-addendum-2026-11-24.json').read_text())
        review=config['identity_reviews'][0]
        row={'media_id':review['media_id'],'source_path':review['source_path'],'subtitle_variant_id':review['subtitle_variant_id'],'title':review['title'],'year':2001,'text':'Исходный текст'}
        result=annotate_subtitle(row,[review])
        self.assertEqual((result['media_id'],result['year']),('tt0295297',2002))
        self.assertEqual(result['unit_scope'],'full_movie')
        self.assertFalse(result['eligible_for_exact_episode_supervision'])
        self.assertEqual(result['source_identity_metadata']['year'],2001)
        self.assertEqual(result['text'],row['text'])

    def test_series_family_cannot_cross_proxy_partitions(self):
        rows=[{'family_id':'same-show','partition':p,'usage':'synthetic_proxy','eligible_for_final_real_world_test':False} for p in ['validation_proxy','test_proxy']]
        with self.assertRaises(ValueError):check_group_separation(rows)

    def test_correcting_sequel_subtitles_does_not_rename_original_film_plot(self):
        reviews=json.loads((ROOT/'data/manifests/corpus-source-addendum-2026-11-24.json').read_text())['identity_reviews']
        for review in reviews:
            plot={'document_id':'original-film-plot','media_id':review['media_id'],'scope':'movie','text':'Сюжет первого фильма.'}
            self.assertEqual(annotate_plot(plot,reviews),plot)

    def test_technical_example_cannot_expose_test_family(self):
        row={'family_id':'show','partition':'test_proxy','usage':'technical_only','eligible_for_final_real_world_test':False}
        with self.assertRaises(ValueError):check_group_separation([row])

    def test_proxy_test_cannot_be_loaded_for_tuning_or_training(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);(p/'manifest.json').write_text(json.dumps({'status':'validated'}))
            with self.assertRaises(ValueError):list(iter_queries(p,partition='test_proxy',purpose='tuning'))
            with self.assertRaises(ValueError):list(iter_queries(p,purpose='training'))

    def test_default_query_input_hides_expected_answer_and_behavior(self):
        with tempfile.TemporaryDirectory() as name:
            p=Path(name);path=p/'validation_proxy.jsonl'
            row={'query_id':'q','text':'Сцена из фильма','language':'ru','acceptable_target_ids':['ttSecret'],'expected_behavior':'retrieve'}
            path.write_text(json.dumps(row)+'\n')
            (p/'manifest.json').write_text(json.dumps({'status':'validated','files':[{'path':path.name,'sha256':file_digest(path)}]}))
            self.assertEqual(list(iter_queries(p)),[{'query_id':'q','text':'Сцена из фильма','language':'ru'}])
            self.assertEqual(list(iter_queries(p,include_labels=True))[0]['acceptable_target_ids'],['ttSecret'])


if __name__=='__main__':unittest.main()
