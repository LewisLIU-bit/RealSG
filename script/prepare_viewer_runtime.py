"""Prepare or check the interactive viewer without replacing system libraries."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from utils.viewer_runtime import (configure_panel_fonts, ensure_tk_runtime,
                                  needs_private_tk, runtime_root, runtime_ready)


def prepare(root):
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as scratch:
        work = Path(scratch)
        subprocess.run(['apt-get', 'download', 'libtk8.6', 'libtcl8.6'], cwd=work, check=True)
        for package in work.glob('*.deb'):
            subprocess.run(['dpkg-deb', '-x', str(package), str(work/'runtime')], check=True)
        if not runtime_ready(work/'runtime'):
            raise RuntimeError('Ubuntu packages lack the required Tcl/Tk 8.6 Xft runtime')
        if root.exists() and any(root.iterdir()):
            raise RuntimeError(f'Incomplete Tk runtime at {root}. Set REALSG_VIEWER_TK_RUNTIME to a new directory.')
        (work/'runtime').rename(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Validate only, without downloads')
    args = parser.parse_args()
    if needs_private_tk() and not runtime_ready(runtime_root()) and not args.check:
        prepare(runtime_root())
    ensure_tk_runtime()
    import tkinter as tk
    # Load the Tcl library even when no display is available.
    tk.Tcl()
    if os.environ.get('DISPLAY'):
        window = tk.Tk()
        try:
            window.withdraw()
            configure_panel_fonts(window)
        finally:
            window.destroy()
    print(json.dumps({'viewer_tk': tk.TkVersion, 'private': bool(os.environ.get('REALSG_VIEWER_TK_READY')),
                      'font_check': 'passed' if os.environ.get('DISPLAY') else 'skipped (no DISPLAY)'}))


if __name__ == '__main__':
    try:
        main()
    except (ImportError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit('Viewer setup failed: ' + str(error))
