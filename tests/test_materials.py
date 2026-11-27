"""核对演练输入的交换格式、张量关系和访问方式。"""
import unittest

import numpy as np
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        first,second = self.data['epochs']
        self.assertEqual(first['end'], second['start'])
        self.assertEqual(second['period'],2*first['period'])
        seal = next(event for event in self.data['events'] if event['op']=='finalize')
        correction = next(event for event in self.data['events'] if event['op']=='replace')
        self.assertLess(correction['at'], seal['watermark'])
        self.assertEqual(self.arrays['kernel'].shape, (3,2,5))
        self.assertGreater(self.arrays['long_stream'].nbytes,self.data['streaming']['budget'])

