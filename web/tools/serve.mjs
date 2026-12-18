import http from 'node:http';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
const dir = process.argv[2] || process.cwd();
const port = Number(process.argv[3] || 8123);
const types = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript', '.json': 'application/json', '.wgsl': 'text/plain; charset=utf-8' };
http.createServer(async (req, res) => {
  try {
    const u = new URL(req.url, 'http://x');
    let p = path.join(dir, decodeURIComponent(u.pathname));
    if (u.pathname === '/') p = path.join(dir, 'index.html');
    const b = await readFile(p);
    res.writeHead(200, { 'content-type': types[path.extname(p)] || 'application/octet-stream' });
    res.end(b);
  } catch { res.writeHead(404); res.end('not found'); }
}).listen(port, '127.0.0.1', () => console.log('serving ' + dir + ' on ' + port));