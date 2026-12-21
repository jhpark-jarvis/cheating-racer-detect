"""Loopback tests with a stand-in worker and tiny payloads; no user footage."""
from argparse import Namespace
from http.client import HTTPConnection
import json
import socket
import threading
import unittest
from unittest.mock import patch
from pathlib import Path

from cheating_racer_detect.errors import AppError
from scripts.road_web import LocalServer, MAX_UPLOAD


class Upload(unittest.TestCase):
    def setUp(self):
        self.calls = []
        def dummy(server, folder, start, end):
            self.calls.append((folder, start, end))
            data = (folder/'source.mp4').read_bytes()
            if data == b'bad':
                raise AppError('UNSUPPORTED_MEDIA', 'sensitive source path')
            root = folder/'result'
            (root/'original').mkdir(parents=True)
            (root/'analysis.json').write_bytes(b'{}')
            (root/'review.mp4').write_bytes(b'review')
            (root/'original/clip.mp4').write_bytes(data)
        args = Namespace(tools='.',device='cpu',ffmpeg_dir=None)
        with patch('scripts.road_web.discover_tools', return_value=Namespace(ffmpeg=Path('ffmpeg.exe'))):
            self.server = LocalServer(0,args,runner=dummy)
        self.thread = threading.Thread(target=self.server.serve_forever,kwargs={'poll_interval':.02})
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.headers = {'X-Review-Token':self.server.token,'Origin':self.server.origin,
                        'Content-Type':'application/octet-stream'}

    def request(self, data=b'payload', path='/analyze?start=1.2&end=', method='POST', **changes):
        conn = HTTPConnection('127.0.0.1',self.server.server_port,timeout=4)
        try:
            conn.request(method,path,data,headers={**self.headers,**changes})
            response = conn.getresponse()
            result = response.status, response.headers, response.read()
            return result
        finally:
            conn.close()

    def test_page_origin_and_nonce(self):
        status, headers, data = self.request(None, '/', 'GET')
        self.assertEqual(status,200)
        self.assertIn(self.server.token.encode(),data)
        self.assertIn(b'const tracksOnly = false',data)
        self.server.tracks_only = True
        self.assertIn(b'const tracksOnly = true',self.request(None,'/','GET')[2])
        self.assertIn("frame-ancestors 'none'",headers['Content-Security-Policy'])
        self.assertNotIn(b'__NONCE__',data)
        self.assertEqual(self.request(None,'/','GET',Host='example.org')[0],404)
        self.assertEqual(self.request(None,'/progress','GET',**{'X-Review-Token':'bad'})[0],404)
        self.assertEqual(self.request(None,'/analysis.json','GET')[0],404)

    def test_reject_cross_origin_bad_token_body_size_and_time(self):
        for changes, status in (({'Origin':'null'},403),({'Host':'evil.invalid'},403),
                                ({'X-Review-Token':'wrong'},403),({'Content-Type':'text/plain'},400),
                                ({'Content-Length':str(MAX_UPLOAD+1)},413)):
            self.assertEqual(self.request(**changes)[0],status)
        for path in ('/analyze?start=..&end=1','/analyze?start=1&end=2&path=a','/analyze?start=1e9&end='):
            self.assertEqual(self.request(path=path)[0],400)
        self.assertEqual(self.calls,[])

    def test_busy_returns_conflict_before_worker(self):
        with self.server.busy:
            self.assertEqual(self.request()[0],409)
        self.assertFalse(self.calls)

    def test_early_rejection_still_delivers_status_with_body_in_flight(self):
        for _ in range(10):
            with socket.create_connection(self.server.server_address, timeout=3) as client:
                request = (f'POST /analyze?start=0&end= HTTP/1.1\r\nHost: {self.server.host}\r\n'
                           'Content-Length: 16384\r\n\r\n')
                client.sendall(request.encode('ascii'))
                client.sendall(bytes(16384))
                with client.makefile('rb') as stream:
                    self.assertIn(b' 403 ', stream.readline())
        self.assertFalse(self.calls)

    def test_failure_redaction_retry_framing_and_cleanup(self):
        status, _, data = self.request(b'bad')
        self.assertEqual(status,422)
        self.assertNotIn('sensitive',json.loads(data))
        with self.server.busy:
            self.assertFalse(self.calls[-1][0].exists())
        status, headers, data = self.request()
        self.assertEqual(status,200)
        self.assertEqual(headers['Cache-Control'],'no-store')
        self.assertEqual((headers['X-Report-Length'],headers['X-Review-Length']),('2','6'))
        self.assertEqual(data,b'{}reviewpayload')
        with self.server.busy:
            self.assertFalse(self.calls[-1][0].exists())
        self.assertEqual(self.calls[-1][1:],('1.2',''))
        self.assertNotEqual(self.calls[0][0],self.calls[1][0])
