"""The execution policy selects exactly one shared mask provider."""
import json
from pathlib import Path
import subprocess
import sys

from .deployment import installed_path

SCRIPT = Path(__file__).resolve().parents[1]
DEFAULT = 'UnSAMv2+_surface_consensus'
MODEL = 'UnSAMv2+'
WORKER = 'granular_masks.py'


def require_current(source):
    if source != DEFAULT:
        raise ValueError('Incompatible mask source. Use a fresh output or the original checkout for older runs.')


def verify_manifest(source, manifest):
    require_current(source)
    if manifest['policy'].get('model') != MODEL:
        raise ValueError('AMG model differs from frozen execution policy; start a separate build')


def upstream():
    return installed_path('unsam_source', SCRIPT/'thirdparty/UnSAMv2').resolve()


def assets():
    from .frontends.mask_archive import sha
    manifest = json.loads((SCRIPT/'realsg/config/install_assets.json').read_text())
    spec = next(row for row in manifest['assets'] if row['path'] == 'unsam/unsam_plus.pt')
    checkpoint = installed_path('unsam_checkpoint', SCRIPT/'thirdparty'/spec['path']).resolve()
    root = upstream()
    revision = manifest['sources']['UnSAMv2']['revision']
    hint = 'Run bash install_realsg.sh --unsam-only'
    if not checkpoint.is_file() or checkpoint.stat().st_size != spec['bytes'] or sha(checkpoint) != spec['sha256']:
        raise ValueError('Missing or invalid UnSAMv2+ checkpoint. ' + hint)
    if not (root/'.git').exists() or not (root/'sam2/sam2/configs/unsamv2_small.yaml').is_file():
        raise ValueError('Missing UnSAMv2 source. ' + hint)
    def git(*args):
        return subprocess.check_output(['git', '-C', root, *args], text=True).strip()
    if git('rev-parse', 'HEAD') != revision or git('status', '--porcelain', '--', 'sam2/sam2', 'sam2/training'):
        raise ValueError('UnSAMv2 source differs from pinned revision. ' + hint)
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=spec['sha256'], upstream_revision=revision)


def load_backend():
    # The upstream project and Meta both expose a package called sam2.
    root = upstream()/'sam2'
    sys.path.insert(0, str(root))
    import sam2
    import training
    for module in (sam2, training):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ImportError('Conflicting package for UnSAMv2+: ' + module.__name__)
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    return build_sam2, SAM2AutomaticMaskGenerator
