"""Serve the demo locally; not intended for external or production traffic."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from assistant import ROOT, KnowledgeIndex, load_documents

INDEX = KnowledgeIndex(load_documents())


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        # Keep demo queries out of the application log.
        pass

    def send_payload(self, status, content_type, payload):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
                         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            self.send_payload(200, "text/html; charset=utf-8", (ROOT / "ui.html").read_bytes())
        else:
            self.send_payload(404, "text/plain; charset=utf-8", b"Not found")

    def do_POST(self):
        if self.path != "/search":
            self.send_payload(404, "text/plain; charset=utf-8", b"Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError
            request = json.loads(self.rfile.read(length))
            if not isinstance(request, dict):
                raise ValueError
            query = request.get("query")
            if not isinstance(query, str) or not 0 < len(query.strip()) <= 500:
                raise ValueError
        except (ValueError, UnicodeDecodeError, json.JSONDecodeError):
            self.send_payload(400, "application/json", b'{"error":"Enter a question of 1-500 characters."}')
            return
        response = INDEX.response(query.strip())
        self.send_payload(200, "application/json; charset=utf-8",
                          json.dumps(response).encode("utf-8"))


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("Local demo: http://127.0.0.1:8765 (Ctrl+C to stop)")
        server.serve_forever()
