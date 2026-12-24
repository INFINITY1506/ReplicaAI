from urllib.request import urlopen
import webbrowser

url = 'http://127.0.0.1:5186'
try:
    with urlopen(url, timeout=2) as response:
        if b'<title>ReplicaAI' not in response.read(512):
            raise RuntimeError('Port 5186 is already occupied.')
except OSError:
    from app import app, research
    from werkzeug.serving import make_server
    server = make_server('127.0.0.1', 5186, app, threaded=True)
    webbrowser.open(url)
    research.recover()
    server.serve_forever()
else:
    webbrowser.open(url)







