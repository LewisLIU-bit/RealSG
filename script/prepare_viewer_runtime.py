"""Prepare a private Tk runtime; does not replace conda or system libraries."""
from pathlib import Path
import json
import subprocess


if __name__ == '__main__':
    root = Path.home()/'.cache/realsg-viewer/tk'
    root.mkdir(parents=True, exist_ok=True)
    subprocess.run(['apt-get', 'download', 'libtk8.6', 'libtcl8.6'], cwd=root, check=True)
    for package in sorted(root.glob('*.deb')):
        subprocess.run(['dpkg-deb', '-x', str(package), str(root)], check=True)
    print(json.dumps({'viewer_tk_runtime': str(root), 'scope': 'viewer subprocess only'}))
