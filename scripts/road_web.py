"""Single-user loopback test harness. Uploads and derived files live for one request."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from urllib.parse import parse_qs, urlsplit

from cheating_racer_detect.errors import AppError
from cheating_racer_detect.paths import local_path
from cheating_racer_detect.tools import discover_tools
from .road_review import model_arguments
from .road_rear import configuration

MAX_UPLOAD = 128*1024**2
PAGE = Path(__file__).with_name('road_web.html')
ERRORS = {
    'REVIEW_LIMIT': '회전 없는 1920×1080 이하 영상에서 120프레임 이내로 선택하세요.',
    'INVALID_RANGE': '영상 길이와 시작·끝 시각을 확인하세요.',
    'UNSUPPORTED_MEDIA': '회전 없는 H.264 MP4와 선택 AAC 음성을 지원합니다.',
    'INVALID_TIMELINE': '영상의 프레임 시각을 확인할 수 없습니다.',
    'EMPTY_INTERVAL': '구간에 프레임이 없습니다.',
    'DEVICE_UNAVAILABLE': '분석 장치를 사용할 수 없습니다.',
    'MODEL_DIGEST': '로컬 가중치가 일치하지 않습니다.',
    'MODEL_SOURCE': '로컬 모델 소스 버전을 확인하세요.',
    'ANALYSIS_FAILED': '분석에 실패했습니다. 영상 형식, 모델 환경, 메모리와 저장 공간을 확인하세요.',
}


def worker(server, folder, start, end):
    # Separate process per job: release all ML allocations, including on retry.
    cmd = [sys.executable, '-B', '-m', 'scripts.road_review', '--progress', '--research',
           '--device', server.device, '--tools', str(server.tools), '--ffmpeg-dir', str(server.bin),
           '--association', server.association, '--start', start, str(folder/'source.mp4'), str(folder/'result')]
    if server.tracks_only:
        cmd.append('--tracks-only')
    if server.rear_model:
        path, digest = server.rear_model
        cmd.extend(['--rear-model', str(path), digest])
    if end:
        cmd.extend(['--end', end])
    error = 'ANALYSIS_FAILED'
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                          cwd=PAGE.parent.parent, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as child:
        for line in child.stderr:
            match = re.fullmatch(rb'FRAME (\d+) (\d+)', line.strip())
            if match:
                server.progress = tuple(map(int, match.groups()))
            elif line.strip():
                code = line.split()[0].decode('ascii', 'ignore')
                if code in ERRORS:
                    error = code
        if child.wait():
            raise AppError(error, ERRORS[error])


class LocalServer(ThreadingHTTPServer):
    daemon_threads = False
    allow_reuse_address = False

    def __init__(self, port, args, runner=worker):
        self.device = args.device
        self.association = getattr(args, 'association', 'strict')
        self.tracks_only = getattr(args, 'tracks_only', False)
        self.rear_model = configuration(getattr(args, 'rear_model', None))
        self.tools = local_path(args.tools)
        self.bin = discover_tools(args.ffmpeg_dir).ffmpeg.parent
        self.runner = runner
        self.busy = threading.Lock()
        self.progress = (0, 0)
        self.token = secrets.token_urlsafe(32)
        super().__init__(('127.0.0.1', port), Handler)
        self.host = f'127.0.0.1:{self.server_port}'
        self.origin = 'http://'+self.host

    def handle_error(self, request, client_address):
        print('REQUEST_FAILED', file=sys.stderr)


class Handler(BaseHTTPRequestHandler):
    timeout = 30
    server_version = 'RoadReview'
    sys_version = ''

    def log_message(self, *args):
        pass

    def headers_for(self, code, mime, size):
        self.send_response(code)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Cross-Origin-Resource-Policy', 'same-origin')
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(size))

    def reply(self, code, message):
        data = json.dumps(message, ensure_ascii=False).encode()
        self.headers_for(code, 'application/json; charset=utf-8', len(data))
        self.end_headers()
        self.wfile.write(data)
        if code >= 400 and self.command == 'POST':
            # Closing while the client is still writing can reset the socket
            # on Windows and discard the rejection. Send FIN first and drain
            # at most a small in-flight prefix, never a declared large upload.
            self.close_connection = True
            try:
                self.wfile.flush()
                self.connection.shutdown(socket.SHUT_WR)
                self.connection.settimeout(.15)
                for _ in range(4):
                    if not self.rfile.read1(16384):
                        break
            except OSError:
                pass

    def trusted(self):
        return (self.headers.get_all('Host') == [self.server.host]
                and self.headers.get_all('X-Review-Token') == [self.server.token])

    def do_GET(self):
        if self.path == '/progress' and self.trusted():
            return self.reply(200, self.server.progress)
        if self.path != '/' or self.headers.get_all('Host') != [self.server.host]:
            return self.reply(404, 'Not found')
        nonce = secrets.token_urlsafe(24)
        data = (PAGE.read_text(encoding='utf8').replace('__NONCE__', nonce)
                .replace('__TOKEN__', self.server.token).replace('__DEVICE__', self.server.device.upper())
                .replace('__MODE__', self.server.association.upper())
                .replace('__TRACKS_ONLY__', json.dumps(self.server.tracks_only)).encode())
        self.headers_for(200, 'text/html; charset=utf-8', len(data))
        self.send_header('Content-Security-Policy', f"default-src 'none'; style-src 'nonce-{nonce}'; "
                         f"script-src 'nonce-{nonce}'; connect-src 'self' blob:; media-src blob:; "
                         "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if not self.trusted() or self.headers.get_all('Origin') != [self.server.origin]:
            return self.reply(403, '이 페이지를 다시 열어 주세요.')
        if (self.headers.get_all('Content-Type') != ['application/octet-stream']
                or 'Transfer-Encoding' in self.headers or len(self.headers.get_all('Content-Length', [])) != 1
                or not re.fullmatch(r'[0-9]{1,10}', self.headers['Content-Length'])):
            return self.reply(400, '업로드 형식을 확인하세요.')
        length = int(self.headers['Content-Length'])
        if not 0 < length <= MAX_UPLOAD:
            return self.reply(413, '128 MiB 이하 파일을 선택하세요.')
        if not re.fullmatch(r'/analyze\?start=[0-9.]{1,19}&end=[0-9.]{0,19}', self.path):
            return self.reply(400, ERRORS['INVALID_RANGE'])
        query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
        start, end = query['start'][0], query['end'][0]
        if any(not re.fullmatch(r'[0-9]{1,6}(?:\.[0-9]{1,12})?', value)
               for value in (start, end) if value):
            return self.reply(400, ERRORS['INVALID_RANGE'])
        if not self.server.busy.acquire(blocking=False):
            return self.reply(409, '다른 분석이 끝난 뒤 다시 시도하세요.')
        self.server.progress = (0, 0)
        try:
            with tempfile.TemporaryDirectory(prefix='crd-upload-', dir=local_path(tempfile.gettempdir())) as name:
                folder = Path(name)
                with (folder/'source.mp4').open('xb') as output:
                    while length:
                        part = self.rfile.read(min(1024**2, length))
                        if not part:
                            return self.reply(400, '전송이 중단되었습니다.')
                        output.write(part)
                        length -= len(part)
                try:
                    self.server.runner(self.server, folder, start, end)
                except AppError as error:
                    return self.reply(422, ERRORS.get(error.code, ERRORS['ANALYSIS_FAILED']))
                files = [local_path(folder/'result'/path) for path in
                         ('analysis.json', 'review.mp4', 'original/clip.mp4')]
                sizes = [path.stat().st_size for path in files]
                self.headers_for(200, 'application/octet-stream', sum(sizes))
                self.send_header('X-Report-Length', str(sizes[0]))
                self.send_header('X-Review-Length', str(sizes[1]))
                self.end_headers()
                for path in files:
                    with path.open('rb') as stream:
                        shutil.copyfileobj(stream, self.wfile, 256*1024)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        finally:
            self.server.progress = (0, 0)
            self.server.busy.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_arguments(parser)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--open', action='store_true', help='open the loopback page in your browser')
    args = parser.parse_args()
    with LocalServer(args.port, args) as server:
        print(server.origin, flush=True)
        if args.open:
            import webbrowser
            webbrowser.open(server.origin)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
