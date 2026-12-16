"""Local-only demo server. Uses exact V2 benchmark; no raw-data endpoint."""
import os, sys, json, argparse, threading
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'research_v2'))
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
lock=threading.Lock()
CASES={'single','null','persistent','multi','continuous','interaction','long_tail','redundant','common_hidden','post_entry'}
class Handler(BaseHTTPRequestHandler):
    def respond(self,status,data,content_type='application/json'):
        b=data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode('utf-8')
        self.send_response(status); self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(b)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path in ('/','/index.html'):
            self.respond(200,(root/'index.html').read_bytes(),'text/html; charset=utf-8')
        elif self.path=='/api/health':self.respond(200,{'model':'research-v2','data':'synthetic-only'})
        else:self.respond(404,{'error':'Not found'})
    def do_POST(self):
        if self.path!='/api/run':self.respond(404,{'error':'Not found'});return
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 1<=n<=4096:raise ValueError('Payload invalid')
            p=json.loads(self.rfile.read(n));c=p['case'];s=p['seed']
            if c not in CASES or type(s) is not int or not 0<=s<=999999:raise ValueError('Case or seed invalid')
        except (ValueError,KeyError,TypeError):self.respond(400,{'error':'Skenario atau seed tidak valid'});return
        if not lock.acquire(blocking=False):self.respond(409,{'error':'Satu eksperimen sedang berjalan'});return
        try:
            from benchmark import evaluate
            rows=evaluate((c,s,1200))
            self.respond(200,{'case':c,'seed':s,'rows':rows})
        except Exception as e:
            self.respond(500,{'error':str(e)})
        finally:lock.release()
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=8765);p=a.parse_args()
    print(f'Spillover Lab — buka http://127.0.0.1:{p.port}',flush=True);ThreadingHTTPServer(('127.0.0.1',p.port),Handler).serve_forever()
