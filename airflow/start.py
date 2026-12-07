import os
import tempfile
from pathlib import Path

runtime = Path(tempfile.mkdtemp(prefix='airflow-web-'))
os.execvp('airflow', ['airflow', 'webserver', '--hostname', '0.0.0.0', '--port', '8080',
                      '--workers', '1', '--pid', str(runtime / 'webserver.pid')])
