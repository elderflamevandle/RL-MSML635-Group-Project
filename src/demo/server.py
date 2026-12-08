"""Portable loopback-only HTML demo with local Qwen and LoRA inference."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import secrets
import sys
import threading

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from demo_support import LocalComparison, passages_from_text, load_catalog, model_labels

MODEL = None
LOCK = threading.Lock()
TOKEN = secrets.token_urlsafe(32)
MAX_BODY = 600_000
DEVICE = 'auto'


def featured_examples():
    return json.loads((HERE / 'data/examples.json').read_text())


def validate_request(data):
    if not isinstance(data, dict):
        raise ValueError('Request must be a JSON object')
    question, reference = data.get('question'), data.get('reference', '')
    choice = data.get('model', 'all')
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Enter a question')
    if not isinstance(reference, str):
        raise ValueError('Reference must be text')
    if len(question) > 8000:
        raise ValueError('Question is too long')
    if choice not in ('all', 'Baseline', *load_catalog()['models']):
        raise ValueError('Choose a model from the GRPO/DAPO catalog')
    return question.strip(), passages_from_text(reference), (None if choice == 'all' else
                                                            ['Baseline'] if choice == 'Baseline' else ['Baseline', choice])


class Handler(BaseHTTPRequestHandler):
    def send(self, status, body, mime='application/json; charset=utf-8'):
        raw = body.encode('utf-8') if isinstance(body, str) else json.dumps(body).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path == '/api/models':
            self.send(200, {'labels': model_labels(), 'models': load_catalog()['models']})
            return
        if self.path == '/api/examples':
            self.send(200, featured_examples())
            return
        if self.path == '/api/status':
            self.send(200, {'ready': MODEL is not None, 'busy': LOCK.locked(),
                            'token': TOKEN, 'info': MODEL.info if MODEL else None})
            return
        assets = {'/': ('index.html', 'text/html'), '/app.js': ('app.js', 'text/javascript'),
                  '/custom': ('custom.html', 'text/html'),
                  '/featured.js': ('featured.js', 'text/javascript'),
                  '/shared.js': ('shared.js', 'text/javascript'),
                  '/style.css': ('style.css', 'text/css')}
        if self.path not in assets:
            self.send(404, {'error': 'Not found'})
            return
        filename, mime = assets[self.path]
        self.send(200, (HERE / 'web' / filename).read_text(), mime + '; charset=utf-8')

    def do_POST(self):
        global MODEL
        if self.path != '/api/generate':
            self.send(404, {'error': 'Not found'})
            return
        # A per-process token prevents unrelated web pages from triggering inference.
        if not secrets.compare_digest(self.headers.get('X-Demo-Token', ''), TOKEN):
            self.send(403, {'error': 'Reload this page and try again'})
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= MAX_BODY:
                self.send(413, {'error': 'Request too large; upload a smaller text file'})
                return
            data = json.loads(self.rfile.read(length))
            question, passages, selected = validate_request(data)
        except (ValueError, TypeError):
            self.send(400, {'error': 'Invalid request: enter a question, text reference, and a valid model choice'})
            return
        if not LOCK.acquire(blocking=False):
            self.send(409, {'error': 'Another generation is running. Wait for it to finish.'})
            return
        try:
            if MODEL is None:
                MODEL = LocalComparison(device=DEVICE)
            result = MODEL.compare(question, passages, models=selected, progress=lambda s: print(s, flush=True))
            self.send(200, result)
        except ValueError as error:
            self.send(400, {'error': str(error)})
        except Exception:
            import traceback
            traceback.print_exc()
            self.send(500, {'error': 'Generation failed. Check the terminal for details.'})
        finally:
            LOCK.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    DEVICE = args.device
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Open http://127.0.0.1:{args.port} — Ctrl+C to stop', flush=True)
    print('Models load on the first question. Run python fetch_base.py first if base weights are missing.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
