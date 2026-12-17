import unittest
import json
import threading
from http.client import HTTPConnection
from app import predict, HTTPServer, Handler, TRAIN, TEST, pairs


class TestTriage(unittest.TestCase):
    def test_queues(self):
        for label, text in [('Access','my login is blocked'),('Delivery','shipment delayed again'),('Billing','send my invoice')]:
            self.assertEqual(predict(text)['route'], label)

    def test_unknown(self):
        self.assertEqual(predict('xyzzy')['route'], 'Manual review')

    def test_scores(self):
        self.assertAlmostEqual(sum(predict('package')['scores'].values()), 1)

    def test_split(self):
        self.assertTrue(set(dict(pairs(TRAIN))).isdisjoint(dict(pairs(TEST))))

    def test_invalid(self):
        for value in [None, ' ', 'x'*1001, []]:
            with self.assertRaises(ValueError):
                predict(value)

    def test_http(self):
        with HTTPServer(('127.0.0.1',0), Handler) as server:
            thread = threading.Thread(target=server.serve_forever,daemon=True)
            thread.start()
            try:
                conn = HTTPConnection(*server.server_address,timeout=5)
                conn.request('GET','/')
                self.assertIn(b'Suggest a queue',conn.getresponse().read())
                for body,status in [('bad',400), ('{}',400), ('{"text":"send my invoice"}',200)]:
                    conn.request('POST','/predict',body,{'Content-Type':'application/json'})
                    res = conn.getresponse()
                    self.assertEqual(res.status,status)
                    result=json.loads(res.read())
                    if status==200:
                        self.assertEqual(result['route'],'Billing')
                conn.close()
            finally:
                server.shutdown()
                thread.join()
