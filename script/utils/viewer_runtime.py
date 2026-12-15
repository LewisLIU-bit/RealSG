"""Use a private Xft-enabled Tk when the conda build only supports bitmap fonts."""
from pathlib import Path
import os
import sys


def runtime_root():
    return Path(os.environ.get('REALSG_VIEWER_TK_RUNTIME', Path.home()/'.cache/realsg-viewer/tk')).expanduser().resolve()


def runtime_ready(root):
    lib = root/'usr/lib/x86_64-linux-gnu'
    share = root/'usr/share/tcltk'
    return (all(path.is_file() for path in (lib/'libtcl8.6.so', lib/'libtk8.6.so',
                                            share/'tcl8.6/init.tcl', share/'tk8.6/tk.tcl'))
            and b'libXft.so' in (lib/'libtk8.6.so').read_bytes())


def needs_private_tk():
    if sys.platform != 'linux' or os.environ.get('REALSG_VIEWER_TK_READY'):
        return False
    # A venv can inherit _tkinter and its shared libraries from a conda base.
    candidates = (Path(prefix) / 'lib/libtk8.6.so' for prefix in (sys.prefix, sys.base_prefix))
    conda_tk = next((path for path in candidates if path.is_file()), None)
    return conda_tk is not None and b'libXft.so' not in conda_tk.read_bytes()


def ensure_tk_runtime():
    if not needs_private_tk():
        return
    root = runtime_root()
    libraries = [root/'usr/lib/x86_64-linux-gnu'/name for name in ('libtcl8.6.so', 'libtk8.6.so')]
    if not runtime_ready(root):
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
        raise RuntimeError('Install fonts-dejavu-core or fonts-noto-cjk and run script/prepare_viewer_runtime.py')
    for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont', 'TkFixedFont'):
        font.nametofont(name, root).configure(family=family, size=10)
    root.option_add('*Font', (family, 10))
