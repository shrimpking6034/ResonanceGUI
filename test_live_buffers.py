import unittest
import weakref
from bisect import bisect_left
import numpy as np

from live_buffers import RollingBuffer, PendingBatches


class RollingBufferTests(unittest.TestCase):
    def test_interleaved_eviction_matches_list_and_bounds_storage(self):
        expected=list(range(10000))
        actual=RollingBuffer(expected)
        for i in range(500):
            values=list(range(10000+i*37,10000+(i+1)*37))
            expected.extend(values); actual.extend(values)
            del expected[:37]; del actual[:37]
            self.assertEqual(actual,expected)
            self.assertLessEqual(len(actual._data),2*len(actual)+4096)
        self.assertEqual(actual[-1],expected[-1])
        self.assertEqual(bisect_left(actual,expected[123]),123)
        for key in (slice(None),slice(2,20,3),slice(None,None,-1),slice(-8,None),slice(10,0,-2)):
            self.assertEqual(actual[key],expected[key])

    def test_prefix_expiration_releases_objects_without_shifting_backing_list(self):
        class Item: pass
        item=Item(); reference=weakref.ref(item)
        data=RollingBuffer([item]+list(range(10000)))
        backing=data._data
        del item
        del data[:1]
        self.assertIsNone(reference())
        self.assertIs(data._data,backing)
        self.assertEqual(data[0],0)

    def test_worker_snapshot_is_detached_and_mutation_matches_list(self):
        data=RollingBuffer(range(50)); del data[:10]
        snapshot=np.asarray(data,dtype=float)
        data[-1]=999
        self.assertEqual(snapshot[-1],49)
        expected=list(range(10,49))+[999]
        data[-3:]=[1,2]; expected[-3:]=[1,2]
        del data[2:7:2]; del expected[2:7:2]
        data.insert(-1,777); expected.insert(-1,777)
        self.assertEqual(data,expected)
        del data[:]
        self.assertEqual(data,[])
        self.assertEqual(len(data._data),0)


class PendingBatchTests(unittest.TestCase):
    def test_coalesces_wakeups_preserves_order_and_rearms_after_drain(self):
        pending=PendingBatches(100)
        self.assertTrue(pending.push([1,2]))
        self.assertFalse(pending.push([3]))
        self.assertFalse(pending.push([4,5]))
        self.assertEqual(pending.take(),[1,2,3,4,5])
        self.assertEqual(pending.take(),[])
        self.assertTrue(pending.push([6]))
        self.assertEqual(pending.take(),[6])

    def test_backlog_fails_explicitly_and_retains_already_received_samples(self):
        pending=PendingBatches(3)
        pending.push([1,2])
        with self.assertRaises(BufferError): pending.push([3,4])
        self.assertEqual(pending.take(),[1,2])


if __name__=='__main__': unittest.main()
