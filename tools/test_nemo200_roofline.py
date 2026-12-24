import unittest
from nemo200_roofline import summarize, EXPERT_BYTES
class RooflineTest(unittest.TestCase):
    def test_only_single_decode(self):
        rows=[{'kind':'decode_window','tokens':10,'cpu_experts':1400,'gpu_experts':1400,'dur_ms':100},
              {'kind':'decode_window','tokens':10,'cpu_experts':200,'gpu_experts':100,'dur_ms':100,'drafts_offered':8},
              {'kind':'prefill_chunk','tokens':20,'cpu_experts':99,'gpu_experts':99,'dur_ms':100}]
        v=summarize({'events':rows},96)
        self.assertEqual(EXPERT_BYTES,3342336)
        self.assertEqual(v['gpu_route_fraction'],.5)
        self.assertEqual(v['routes_per_emitted_token'],280)
        self.assertEqual(v['window_decode_tps'],100)
        self.assertAlmostEqual(v['streaming_model_target_required_GB_s'],93.585408)
        self.assertEqual(v['windows_excluded'],1)
        with self.assertRaises(ValueError): summarize({'events':[]},96)
        with self.assertRaises(ValueError): summarize({'events':rows},float('inf'))
if __name__=='__main__': unittest.main()
