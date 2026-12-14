import http.client
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from server import Handler


class LocalServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body, headers or {})
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    def test_ui(self):
        status, body = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"Local procurement assistant", body)

    def test_search(self):
        status, body = self.request("POST", "/search", json.dumps({"query": "three-way match"}),
                                    {"Content-Type": "application/json"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["sources"][0]["id"], "DEMO-10")

    def test_invalid_input(self):
        status, _ = self.request("POST", "/search", '{"query":null}',
                                 {"Content-Type": "application/json"})
        self.assertEqual(status, 400)

    def test_no_file_endpoint(self):
        self.assertEqual(self.request("GET", "/data/documents.json")[0], 404)
