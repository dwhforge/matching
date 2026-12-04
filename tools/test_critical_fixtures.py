"""Independent fixture validation; runs without compiled Rust models."""
import unittest
from critical_fixtures import panels
from assisted_bench import validate


class CriticalSuiteTests(unittest.TestCase):
    def test_fixture_integrity_and_compiler_boundary(self):
        groups = list(panels())
        self.assertEqual(len({g['id'] for g in groups}), len(groups))
        self.assertGreaterEqual(len(groups), 10)
        for g in groups:
            validate(g['request'])
            self.assertNotIn('examples', str(g['request']))
            ids = [r['id'] for r in g['right']]
            self.assertEqual(len(ids), len(set(ids)), g['id'])
            self.assertGreater(len(g['queries']), 0)
            self.assertTrue(g['control']['rules'])
            self.assertTrue(set(g['control']) == {'rules', 'as_of_field'})
            for q in g['queries']:
                self.assertFalse(set(q['expected_ids']) & set(q['dangerous_ids']), g['id'])
                self.assertTrue(set(q['expected_ids'] + q['dangerous_ids']) <= set(ids), g['id'])
                self.assertEqual(set(q['left']['fields']), set(g['request']['intent']['left_schema'][i]['name'] for i in range(len(g['request']['intent']['left_schema']))))
            for rec in g['right']:
                self.assertEqual(set(rec['fields']), set(f['name'] for f in g['request']['intent']['right_schema']))

    def test_117_distinct_industry_queries_with_nine_contrasts(self):
        g = next(g for g in panels() if g['id'] == 'critical-industry-117')
        self.assertEqual(len(g['queries']), 117)
        self.assertEqual(len(set(q['left']['id'] for q in g['queries'])), 117)
        for q in g['queries']:
            self.assertEqual(len(q['expected_ids']), 1)
            self.assertEqual(len(q['dangerous_ids']), 9)
            self.assertNotIn(q['expected_ids'][0], q['dangerous_ids'])

    def test_same_query_switches_gold(self):
        g = {g['id']: g for g in panels()}
        a, b = g['critical-switch-product'], g['critical-switch-operation']
        self.assertEqual(a['right'], b['right'])
        self.assertEqual(a['queries'][0]['left'], b['queries'][0]['left'])
        self.assertNotEqual(set(a['queries'][0]['expected_ids']), set(b['queries'][0]['expected_ids']))

    def test_corporate_roles_distinct(self):
        g = {g['id']: g for g in panels()}
        ids = [g['critical-org-'+mode]['queries'][0]['expected_ids'][0]
               for mode in ['same-legal','parent','subsidiary']]
        self.assertEqual(ids, ['subsidiary-oms','parent-oms','subsidiary-oms'])
        self.assertEqual(g['critical-org-unit-region']['queries'][0]['expected_ids'], ['om-sales'])
        self.assertEqual(g['critical-org-scd2']['control']['as_of_field'], 'date')
        self.assertEqual([q['expected_ids'] for q in g['critical-org-scd2']['queries'][:2]],
                         [['parent-oms'], ['subsidiary-oms']])

    def test_energy_only_no_cpu_and_russian_cases(self):
        gs = {g['id']: g for g in panels()}
        industry = gs['critical-industry-117']
        all_text = str(industry)
        self.assertNotIn('CPU', all_text)
        self.assertNotIn('Микропроцессоры', all_text)
        self.assertTrue(all('IND:' in q['expected_ids'][0] for q in industry['queries']))
        tomsk = gs['critical-ru-tomsk-legal']
        self.assertEqual(tomsk['queries'][0]['expected_ids'], ['transport-tomsk'])
        self.assertEqual(tomsk['queries'][0]['dangerous_ids'], ['production-tomsk'])
        self.assertEqual(tomsk['queries'][2]['expected_ids'], [])
        self.assertIn('critical-ru-gas-operation', gs)
        self.assertIn('critical-trading-instruments', gs)

    def test_scale_near_misses_not_only_random(self):
        g = next(g for g in panels() if g['id'] == 'critical-org-scale-100k')
        self.assertEqual(g['scale'], 100000)
        self.assertEqual(len(g['queries'][0]['dangerous_ids']), 3)


if __name__ == '__main__':
    unittest.main()
