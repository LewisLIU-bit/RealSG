"""Use a private Xft-enabled Tk when the conda build only supports bitmap fonts."""
from pathlib import Path
import os
import sys


def ensure_tk_runtime():
    if sys.platform != 'linux' or os.environ.get('REALSG_VIEWER_TK_READY'):
        return
    conda_tk = Path(sys.prefix) / 'lib/libtk8.6.so'
    if not conda_tk.is_file() or b'libXft.so' in conda_tk.read_bytes():
        return
    root = Path(os.environ.get('REALSG_VIEWER_TK_RUNTIME', Path.home()/'.cache/realsg-viewer/tk'))
    libraries = [root/'usr/lib/x86_64-linux-gnu'/name for name in ('libtcl8.6.so', 'libtk8.6.so')]
    if not all(p.is_file() for p in libraries):
        raise RuntimeError('This conda Tk cannot render the viewer text. Run: '
                           + sys.executable + ' ' + str(Path(__file__).parents[1]/'prepare_viewer_runtime.py'))
    env = dict(os.environ)
    env['LD_PRELOAD'] = ':'.join(map(str, libraries)) + (':' + env['LD_PRELOAD'] if env.get('LD_PRELOAD') else '')
    env['TCL_LIBRARY'] = str(root/'usr/share/tcltk/tcl8.6')
    env['TK_LIBRARY'] = str(root/'usr/share/tcltk/tk8.6')
    env['REALSG_VIEWER_TK_READY'] = '1'
    os.execve(sys.executable, [sys.executable] + sys.argv, env)


def configure_panel_fonts(root):
    import ctypes
    import ctypes.util
    import tkinter.font as font
    # Register the existing Windows Chinese font in this process only.
    path = Path('/mnt/c/Windows/Fonts/msyh.ttc')
    if path.is_file():
        library = ctypes.util.find_library('fontconfig')
        if library:
            fc = ctypes.CDLL(library)
            fc.FcConfigGetCurrent.restype = ctypes.c_void_p
            fc.FcConfigAppFontAddFile.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            fc.FcConfigBuildFonts.argtypes = [ctypes.c_void_p]
            config = fc.FcConfigGetCurrent()
            fc.FcConfigAppFontAddFile(config, os.fsencode(path)); fc.FcConfigBuildFonts(config)
    families = font.families(root)
    family = next((f for f in ('Microsoft YaHei', 'Noto Sans CJK SC', 'DejaVu Sans') if f in families), None)
    if family is None:
        raise RuntimeError('Viewer requires scalable Tk fonts; use script/prepare_viewer_runtime.py')
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkFixedFont'):
        font.nametofont(name, root).configure(family=family, size=10)
    root.option_add('*Font', (family, 10))
