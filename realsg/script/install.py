#!/usr/bin/env python3
"""Install or check RealSG without starting construction or paid API requests."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import subprocess
import sys
import time
import tempfile
import urllib.error
import urllib.parse
import urllib.request

sys.dont_write_bytecode = True
from realsg.proxy_env import child_environment

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'realsg/script/realsg/config'

class InstallError(RuntimeError):
    pass

class DownloadRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        result = super().redirect_request(request, fp, code, message, headers, newurl)
        if result is not None and urllib.parse.urlsplit(request.full_url).netloc != urllib.parse.urlsplit(newurl).netloc:
            result.remove_header('Authorization')
        return result

def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + '.tmp')
    with pending.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write(chr(10))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)

def redact(text):
    for key in ('GH_TOKEN', 'GITHUB_TOKEN', 'HF_TOKEN', 'REALSG_GPT_API_KEY', 'REALSG_SESSION_API_KEY'):
        if os.environ.get(key):
            text = text.replace(os.environ[key], '[REDACTED]')
    text = re.sub(r'(https?://[^\s?]+)\?\S+', r'\1?[REDACTED]', text)
    text = re.sub(r'(https?://)[^\s/@]+:[^\s/@]+@', r'\1[REDACTED]@', text)
    text = re.sub(r'(?i)(socks[45]?h?://)[^/\s]*@', r'\1[REDACTED]@', text)
    return re.sub(r'\b(?:sk-[\w-]{12,}|gh[pousr]_[\w]{15,}|github_pat_[\w_]{15,})', '[REDACTED]', text)

def event(operation, status, **values):
    print(json.dumps({'installation': operation, 'status': status, **values}), flush=True)

def safe_target(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise InstallError('Unsafe model manifest path')
    target = root / rel
    if not target.resolve().is_relative_to(root.resolve()):
        raise InstallError('Model path escapes the asset directory: ' + relative)
    return target

def verify_asset(path, spec):
    return path.is_file() and path.stat().st_size == spec['bytes'] and digest(path) == spec['sha256']

def download(spec, target, scratch, *, retries=4, offline=False, headers=None):
    """Resume exact Range responses; restart servers that ignore Range."""
    target, scratch = Path(target), Path(scratch)
    if verify_asset(target, spec):
        event('download', 'reused', asset=spec['path'])
        return
    if offline:
        raise InstallError('Missing or invalid offline model: ' + str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    pending = scratch / (spec['sha256'] + '.part')
    for attempt in range(retries):
        try:
            offset = pending.stat().st_size if pending.exists() else 0
            if offset >= spec['bytes']:
                if offset == spec['bytes'] and digest(pending) == spec['sha256']:
                    break
                pending.unlink()
                offset = 0
            request_headers = {'User-Agent': 'RealSG-installer', 'Accept-Encoding': 'identity', **(headers or {})}
            if offset:
                request_headers['Range'] = 'bytes=' + str(offset) + '-'
            opener = urllib.request.build_opener(DownloadRedirect())
            with opener.open(urllib.request.Request(spec['url'], headers=request_headers), timeout=45) as response:
                partial = response.status == 206
                if partial:
                    match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                    if not match or int(match[1]) != offset or int(match[3]) != spec['bytes']:
                        raise InstallError('Invalid model download Range response')
                elif response.status == 200:
                    offset = 0
                else:
                    raise InstallError('Unexpected model server response')
                last = 0.
                with pending.open('ab' if partial else 'wb') as stream:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        stream.write(block)
                        offset += len(block)
                        if offset > spec['bytes']:
                            raise InstallError('Download exceeds pinned model size')
                        if time.monotonic() - last >= 3:
                            event('download', 'running', asset=spec['path'], completed=offset,
                                  total=spec['bytes'], percent=round(100 * offset / spec['bytes'], 1))
                            last = time.monotonic()
                    stream.flush()
                    os.fsync(stream.fileno())
            if not verify_asset(pending, spec):
                if pending.stat().st_size >= spec['bytes']:
                    pending.rename(pending.with_suffix('.invalid.' + str(time.time_ns())))
                raise InstallError('Model size or SHA256 differs: ' + spec['path'])
            break
        except (OSError, urllib.error.URLError, http.client.HTTPException, InstallError) as error:
            if attempt + 1 == retries:
                raise InstallError('Download failed: ' + spec['path'] + '; repeat to resume. ' + redact(str(error))) from None
            event('download', 'retrying', asset=spec['path'], attempt=attempt + 1)
            time.sleep(min(2 ** attempt, 8))
    if target.exists():
        shutil.move(str(target), str(scratch / ('previous_' + spec['path'].replace('/', '_') + '_' + str(time.time_ns()))))
    try:
        shutil.copyfile(pending, target)
        if not verify_asset(target, spec):
            raise InstallError('Installed model copy failed verification: ' + spec['path'])
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    pending.unlink()
    event('download', 'complete', asset=spec['path'])

class Installer:
    def __init__(self, args):
        self.args = args
        self.assets = Path(args.asset_root or ROOT / 'realsg/script/thirdparty').expanduser().resolve()
        if self.assets.is_relative_to(ROOT) and self.assets != ROOT / 'realsg/script/thirdparty':
            raise InstallError('Inside RealSG, model assets must use the existing realsg/script/thirdparty directory')
        default = Path.home() / 'datasets/research_records/realsg_installation' / hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
        self.records = Path(args.records or default).expanduser().resolve()
        if self.records.is_relative_to(ROOT):
            raise InstallError('Logs and temporary files must stay outside RealSG; use --records')
        self.manifest = json.loads((CONFIG / 'install_assets.json').read_text())
        self.runtime = ROOT / 'realsg/.runtime'
        self.main = Path(args.main_python).expanduser().absolute() if args.main_python else self.runtime / 'main/bin/python'
        self.seg = self.runtime / 'segmast3r/bin/python'
        self.spatial = Path(args.spatial_python).expanduser().absolute() if args.spatial_python else self.runtime / 'spatiallm/bin/python'
        self.state, self.log = {}, None
        self.env = {**child_environment(), 'PYTHONDONTWRITEBYTECODE': '1', 'TMPDIR': str(self.records / 'tmp'),
                    'PIP_CACHE_DIR': str(self.records / 'pip-cache'), 'HF_HOME': str(self.records / 'huggingface'),
                    'MAX_JOBS': str(args.jobs)}

    def run(self, command, *, cwd=None, env=None, capture=False):
        if self.args.offline and 'pip' in command and 'install' in command:
            command = [*command, '--no-index']
        process = subprocess.Popen(list(map(str, command)), cwd=cwd or ROOT, env={**self.env, **(env or {})}, start_new_session=True,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        output = []
        try:
            for line in process.stdout:
                cleaned = redact(line)
                if self.log:
                    self.log.write(cleaned)
                    self.log.flush()
                if capture:
                    output.append(cleaned)
                else:
                    print(cleaned, end='', flush=True)
            code = process.wait()
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
        if code:
            raise InstallError('Command failed (exit ' + str(code) + '): ' + str(command[0]) + '; inspect ' + str(self.records / 'install.log'))
        return ''.join(output)

    def python_check(self, python, script):
        return self.run([python, '-B', '-c', script], capture=True)

    def step(self, name, fingerprint, operation, check):
        key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
        if self.state.get(name) == key:
            try:
                if check():
                    event(name, 'reused')
                    return
            except (InstallError, OSError):
                pass
        event(name, 'running')
        operation()
        if not check():
            raise InstallError('Installation check failed: ' + name)
        self.state[name] = key
        atomic_json(self.records / 'state.json', self.state)
        event(name, 'complete')

    def ensure_venv(self, python, base, overlay=False):
        if python.exists():
            self.python_check(python, 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,12)')
        else:
            self.run([base, '-B', '-m', 'venv', *(['--system-site-packages'] if overlay else []), python.parent.parent])
        if overlay:
            # A venv made from another venv does not inherit its site-packages.
            purelib = self.python_check(base, 'import sysconfig; print(sysconfig.get_path("purelib"))').strip()
            self.python_check(python, 'import sysconfig; from pathlib import Path; '
                              'p=Path(sysconfig.get_path("purelib"))/"realsg_main_dependencies.pth"; '
                              'p.write_text(' + repr('import site; site.addsitedir(' + repr(purelib) + ')' + chr(10)) + ')')

    def restore_missing_source(self, folder):
        # A valid HEAD/.git can coexist with an empty or partial worktree.
        tree = self.run(['git', '-C', folder, 'ls-tree', '-r', '-z', 'HEAD'], capture=True)
        missing = []
        for item in tree.split(chr(0)):
            if not item:
                continue
            metadata, relative = item.split(chr(9), 1)
            if metadata.split()[1] == 'blob' and not os.path.lexists(folder / relative):
                missing.append(relative)
        for offset in range(0, len(missing), 64):
            self.run(['git', '-C', folder, 'restore', '--source=HEAD', '--worktree',
                      '--ignore-skip-worktree-bits', '--', *missing[offset:offset + 64]])
        if missing:
            event('sources', 'restored', source=str(folder), files=len(missing))

    def sources(self):
        for rel, revision in self.manifest['submodules'].items():
            if not (ROOT / rel / '.git').exists():
                if self.args.offline:
                    raise InstallError('Missing offline source: ' + rel)
                self.run(['git', 'submodule', 'update', '--init', '--checkout', '--', rel])
            actual = self.run(['git', '-C', str(ROOT / rel), 'rev-parse', 'HEAD'], capture=True).strip()
            if actual != revision:
                raise InstallError('Third-party checkout differs from its pinned gitlink: ' + rel)
            self.restore_missing_source(ROOT / rel)
        self.upstream_sources(self.manifest['sources'])

        self.check_sources()

    def upstream_sources(self, sources):
        for name, spec in sources.items():
            folder = ROOT / 'realsg/script/thirdparty' / name
            if not (folder / '.git').exists():
                if self.args.offline:
                    raise InstallError('Missing offline source: ' + name)
                if folder.exists() and any(folder.iterdir()):
                    raise InstallError('Refusing to replace non-Git source: ' + str(folder))
                self.run(['git', 'init', str(folder)])
                self.run(['git', '-C', str(folder), 'remote', 'add', 'origin', spec['url']])
            head = subprocess.run(['git', '-C', str(folder), 'rev-parse', 'HEAD'], capture_output=True, text=True)
            if head.returncode or head.stdout.strip() != spec['revision']:
                if self.run(['git', '-C', str(folder), 'status', '--porcelain'], capture=True).strip():
                    raise InstallError('Refusing to overwrite modified upstream source: ' + str(folder))
                if self.args.offline:
                    raise InstallError('Wrong offline source revision: ' + name)
                options = []
                if name == 'UnSAMv2':
                    self.run(['git', '-C', folder, 'sparse-checkout', 'set', 'sam2/sam2', 'sam2/training'])
                    options = ['--filter=blob:none']
                self.run(['git', '-C', str(folder), 'fetch', '--depth', '1', *options, 'origin', spec['revision']])
                self.run(['git', '-C', str(folder), 'checkout', '--detach', spec['revision']])
            if name == 'UnSAMv2':
                for required in ('sam2/sam2/configs/unsamv2_small.yaml', 'sam2/training/utils/checkpoint_utils.py'):
                    if not (folder / required).is_file():
                        raise InstallError('Incomplete UnSAMv2 checkout: ' + required)
            else:
                self.restore_missing_source(folder)
            dirty = self.run(['git', '-C', str(folder), 'status', '--porcelain', '--untracked-files=no'], capture=True).strip()
            if dirty:
                raise InstallError('Upstream source has local changes: ' + str(folder))

    def check_sources(self):
        seg = json.loads((CONFIG / 'segmast3r_model.json').read_text())
        marker = '/realsg/script/thirdparty/segmast3r/'
        for row in seg['code_assets']:
            path = ROOT / 'realsg/script/thirdparty/segmast3r' / row['path'].split(marker, 1)[1]
            if not path.is_file() or digest(path) != row['sha256']:
                raise InstallError('Missing or modified pinned SegMASt3R source: ' + str(path))
        if not (ROOT / 'realsg/script/thirdparty/aq3d_segmentator/csrc/CMakeLists.txt').is_file():
            raise InstallError('Required AQ3D source missing')

    def main_environment(self):
        if self.args.main_python:
            self.python_check(self.main, 'import torch,torchvision,open3d,cv2,numpy,scipy,transformers,sentence_transformers,timm,iopath,natsort')
        else:
            self.ensure_venv(self.main, sys.executable)
            self.run([self.main, '-B', '-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel'])
            self.run([self.main, '-B', '-m', 'pip', 'install', 'torch==2.14.0', 'torchvision==0.29.0', '--index-url', 'https://download.pytorch.org/whl/cu130'])
            self.run([self.main, '-B', '-m', 'pip', 'install', '-r', ROOT / 'requirements.txt'])
        # Only register RealSG. The mask worker selects its pinned backend in-process.
        self.python_check(self.main, 'import sysconfig; from pathlib import Path; '
                          'p=Path(sysconfig.get_paths()["purelib"])/"realsg_main.pth"; '
                          'p.write_text(' + repr(str(ROOT / 'realsg/script') + chr(10)) + ')')
        self.ensure_venv(self.seg, self.main, overlay=True)
        self.run([self.seg, '-B', '-m', 'pip', 'install', '--no-deps', '-r', ROOT / 'realsg/requirements-segmast3r.txt'])

    def main_ok(self):
        self.python_check(self.main, 'import torch,torchvision,open3d,cv2,numpy,scipy,sentence_transformers,timm,iopath,natsort; assert str(torch.__version__)=="2.14.0+cu130"')
        self.python_check(self.seg, 'import huggingface_hub,torch; assert huggingface_hub.__version__=="0.25.2"; assert str(torch.__version__)=="2.14.0+cu130"')
        return True

    def spatial_environment(self):
        if self.args.spatial_python:
            return
        self.ensure_venv(self.spatial, sys.executable)
        self.run([self.spatial, '-B', '-m', 'pip', 'install', '--upgrade', 'pip', 'setuptools', 'wheel'])
        self.run([self.spatial, '-B', '-m', 'pip', 'install', 'torch==2.10.0', 'torchvision==0.25.0', '--index-url', 'https://download.pytorch.org/whl/cu128'])
        self.run([self.spatial, '-B', '-m', 'pip', 'install', '-r', ROOT / 'realsg/requirements-spatiallm.txt'])
        self.run([self.spatial, '-B', '-m', 'pip', 'install', 'torch-scatter==2.1.2', '--no-build-isolation', '--find-links', 'https://data.pyg.org/whl/torch-2.10.0+cu128.html'])

    def spatial_ok(self):
        source = str(ROOT / 'realsg/script/thirdparty/SpatialLM')
        self.python_check(self.spatial, 'import sys; sys.path.insert(0,' + repr(source) + '); import torch,transformers,torch_scatter,spconv.pytorch,spatiallm; assert transformers.__version__=="4.46.1"')
        return True

    def model_assets(self):
        for index, spec in enumerate(self.manifest['assets'], 1):
            target = safe_target(self.assets, spec['path'])
            event('models', 'running', completed=index - 1, total=len(self.manifest['assets']), asset=spec['path'])
            if spec['path'] == 'DAM/latest.pth' and self.args.dam_checkpoint:
                source = Path(self.args.dam_checkpoint).expanduser().resolve(strict=True)
                if not verify_asset(source, spec):
                    raise InstallError('Supplied DAM checkpoint differs from the pinned model')
                if not verify_asset(target, spec) and source != target:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
            headers, resolved = {}, dict(spec)
            if spec['url'].startswith('https://huggingface.co/') and os.environ.get('HF_TOKEN'):
                headers['Authorization'] = 'Bearer ' + os.environ['HF_TOKEN']
            token = os.environ.get('GH_TOKEN') or os.environ.get('GITHUB_TOKEN')
            if spec.get('release_repository') and token and not self.args.offline and not verify_asset(target, spec):
                url = 'https://api.github.com/repos/' + spec['release_repository'] + '/releases/tags/' + spec['release_tag']
                request = urllib.request.Request(url, headers={'Authorization': 'Bearer ' + token, 'User-Agent': 'RealSG-installer'})
                with urllib.request.urlopen(request, timeout=30) as response:
                    release = json.load(response)
                matches = [a for a in release['assets'] if a['name'] == spec['release_asset']]
                if not matches:
                    raise InstallError('Pinned DAM release asset is unavailable')
                resolved['url'] = matches[0]['url']
                headers = {'Authorization': 'Bearer ' + token, 'Accept': 'application/octet-stream'}
            try:
                download(resolved, target, self.records / 'downloads', offline=self.args.offline, headers=headers)
            except InstallError:
                if spec['path'] == 'DAM/latest.pth':
                    raise InstallError('DAM download unavailable. For this private repository, set GH_TOKEN in your shell, or use --dam-checkpoint /path/to/latest.pth. The supplied file must match the pinned SHA256.') from None
                raise
        atomic_json(self.assets / 'SpatialLM/checkpoint/model_identity.json', self.manifest['spatiallm_identity'])

    def compile_aq3d(self):
        build = self.records / 'build/aq3d'
        # Upstream's CMake file hardcodes C++17. Current PyTorch headers require
        # C++20, so generate a scoped build driver outside the source checkout.
        driver = self.records / 'build/aq3d-driver'
        driver.mkdir(parents=True, exist_ok=True)
        original = (ROOT / 'realsg/script/thirdparty/aq3d_segmentator/csrc/CMakeLists.txt').read_text()
        if 'set(CMAKE_CXX_STANDARD 17)' not in original or 'set(SOURCES_LIB segmentator.cpp)' not in original:
            raise InstallError('Unknown AQ3D build configuration; review the pinned source')
        cmake = original.replace('set(CMAKE_CXX_STANDARD 17)', 'set(CMAKE_CXX_STANDARD 20)')
        source = ROOT / 'realsg/script/thirdparty/aq3d_segmentator/csrc/segmentator.cpp'
        cmake = cmake.replace('set(SOURCES_LIB segmentator.cpp)', 'set(SOURCES_LIB "' + str(source) + '")')
        (driver / 'CMakeLists.txt').write_text(cmake)
        prefix = self.python_check(self.main, 'import torch; print(torch.utils.cmake_prefix_path)').strip()
        include = self.python_check(self.main, 'import sysconfig; print(sysconfig.get_path("include"))').strip()
        library = self.python_check(self.main, 'import sysconfig; from pathlib import Path; print(Path(sysconfig.get_config_var("LIBDIR"))/sysconfig.get_config_var("LDLIBRARY"))').strip()
        self.run(['cmake', '-S', driver, '-B', build,
                  '-DCMAKE_PREFIX_PATH=' + prefix, '-DPYTHON_EXECUTABLE=' + str(self.main),
                  '-DPYTHON_INCLUDE_DIR=' + include, '-DPYTHON_LIBRARY=' + library,
                  '-DCMAKE_POLICY_VERSION_MINIMUM=3.18'])
        self.run(['cmake', '--build', build, '--parallel', str(self.args.jobs)])

    def aq3d_ok(self):
        self.python_check(self.main, 'import sys; sys.path.insert(0,' + repr(str(self.records / 'build/aq3d')) + '); import torch,libsegmentator; assert callable(libsegmentator.segment_point)')
        return True

    def compile_rope2d(self):
        command = [self.main, '-B', ROOT / 'realsg/script/build_rope2d.py',
                   '--records', self.records, '--jobs', str(self.args.jobs)]
        if self.args.offline:
            command.append('--offline')
        self.run(command)
        # Assert that the overlay resolves the extension on a fresh interpreter.
        self.rope2d_ok()

    def rope2d_ok(self):
        self.run([self.seg, '-B', ROOT / 'realsg/script/build_rope2d.py',
                  '--records', self.records, '--check'])
        expected = str(self.records / 'build/rope2d/lib')
        self.python_check(self.seg, 'import torch,curope; from pathlib import Path; '
                          'assert Path(curope.__file__).parent==Path(' + repr(expected) + '); print(curope.__file__)')
        return True

    def configure(self):
        output = self.records / 'configuration'
        seg = json.loads((CONFIG / 'segmast3r_model.json').read_text())
        marker = '/realsg/script/thirdparty/segmast3r/'
        for row in seg['code_assets']:
            relative = row['path'].split(marker, 1)[1]
            row['path'] = str(ROOT / 'realsg/script/thirdparty/segmast3r' / relative)
            if digest(row['path']) != row['sha256']:
                raise InstallError('Pinned SegMASt3R source differs: ' + relative)
        seg['checkpoint']['path'] = str(self.assets / 'segmast3r/segmast3r_spp.ckpt')
        atomic_json(output / 'segmast3r_model.json', seg)
        spatial = json.loads((CONFIG / 'spatial_boundary.json').read_text())
        spatial.update(python=str(self.spatial), repository=str(ROOT / 'realsg/script/thirdparty/SpatialLM'), model_path=str(self.assets / 'SpatialLM/checkpoint'))
        atomic_json(output / 'spatial_boundary.json', spatial)
        paths = {'main_python': str(self.main), 'segmast3r_python': str(self.seg), 'segmast3r_checkpoint': seg['checkpoint']['path'],
                 'segmast3r_model_config': str(output / 'segmast3r_model.json'), 'spatial_boundary_config': str(output / 'spatial_boundary.json'),
                 'mirror_root': str(self.assets / 'DAM'), 'mirror_source': str(ROOT / 'realsg/script/thirdparty/DAM'),
                 'dinov3_root': str(self.assets / 'dinov3'), 'minilm_root': str(self.assets / 'minilm'),
                 'unsam_checkpoint': str(self.assets / 'unsam/unsam_plus.pt'),
                 'aq3d_build': str(self.records / 'build/aq3d')}
        atomic_json(ROOT / '.realsg-local.json', {'schema': 'realsg_installation_v1', 'paths': paths, 'records': str(self.records)})
        private = ROOT / '.gpt-vision.local.json'
        if not private.exists():
            atomic_json(private, json.loads((CONFIG / 'gpt_vision.example.json').read_text()))
            private.chmod(0o600)

    def native_reader(self, python, *, install):
        """Use system/venv Eigen first. Keep fallback headers local to this checkout."""
        prefix = Path(self.python_check(python, 'import sys; print(sys.prefix)').strip())
        local = self.runtime / 'eigen3'
        roots = [Path('/usr/include/eigen3'), prefix / 'include/eigen3', local]
        if install and not self.args.offline and not any((p / 'Eigen/Dense').is_file() for p in roots):
            if local.exists():
                raise InstallError(f'Incomplete Eigen directory: {local}. Install libeigen3-dev or repair the directory.')
            if not shutil.which('apt-get') or not shutil.which('dpkg-deb'):
                raise InstallError('Install Eigen headers (Ubuntu: libeigen3-dev) before running setup.')
            self.runtime.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=self.runtime) as tmp:
                work = Path(tmp)
                self.run(['apt-get', 'download', 'libeigen3-dev'], cwd=work)
                packages = list(work.glob('libeigen3-dev_*.deb'))
                if len(packages) != 1:
                    raise InstallError('Expected one libeigen3-dev package')
                self.run(['dpkg-deb', '-x', packages[0], work / 'unpacked'])
                usr = work / 'unpacked/usr'
                headers = usr / 'include/eigen3'
                if not (headers / 'Eigen/Dense').is_file():
                    raise InstallError('Missing Eigen/Dense in libeigen3-dev package')
                shutil.copyfile(usr / 'share/doc/libeigen3-dev/copyright', headers / 'copyright')
                headers.rename(local)
            event('eigen', 'installed', directory=str(local))
        try:
            self.run([python, '-B', '-c',
                      'import tempfile; from realsg.frontend_export import _build_native_reader; '
                      'tmp = tempfile.TemporaryDirectory(); _build_native_reader(tmp.name); tmp.cleanup()'])
        except InstallError as error:
            raise InstallError('Native reader compilation failed. Check g++, libeigen3-dev and include/json. '
                               + str(error)) from None
        event('native_reader', 'complete')

    def runtime_checks(self, python, *, install=False):
        self.native_reader(python, install=install)
        self.run([python, '-B', ROOT / 'realsg/script/realsg/frontends/mv3dis_run.py', '--help'], capture=True)
        # Construct and close a client without a real credential or an HTTP request.
        try:
            self.python_check(python, 'from realsg.gpt_vision import Settings; '
                              'Settings("https://example.invalid/v1", "probe", "offline").client().close()')
        except InstallError:
            raise InstallError('Cannot initialize the vision client. Check the OpenAI SDK and HTTP_PROXY, '
                               'HTTPS_PROXY and ALL_PROXY. See docs/INSTALLATION.md.') from None
        event('mv3dis_and_client', 'complete', paid_requests=0)
        if self.args.no_viewer:
            event('viewer', 'skipped')
            return
        command = [python, '-B', ROOT / 'script/prepare_viewer_runtime.py']
        if not install or self.args.offline:
            command.append('--check')
        try:
            self.run(command)
        except InstallError as error:
            raise InstallError('Check Tk, fonts and DISPLAY, or use --no-viewer for a compute host. '
                               + str(error)) from None

    def check(self, *, runtime_checked=False):
        installed = ROOT / '.realsg-local.json'
        if not installed.is_file():
            raise InstallError('No completed installation configuration; run bash install_realsg.sh')
        paths = json.loads(installed.read_text())['paths']
        if not runtime_checked:
            self.runtime_checks(paths['main_python'])
        self.verify_installed_assets(paths)
        env = {**self.env, 'REALSG_LOCAL_CONFIG': str(installed), 'PYTHONPATH': str(ROOT / 'realsg/script')}
        probe = ('from realsg.segmast3r_adapter import model_binding; model_binding(); '
                 'from realsg.spatial_boundary import frozen_policy,load_policy,verify_model; verify_model(load_policy(frozen_policy())); '
                 'from realsg.mirror_detection import frozen_policy as mirror; mirror(); '
                 'from realsg.text_features import _text_manifest; _text_manifest(); '
                 'from realsg.stages.dinov3_visual_embeddings import MODEL_DIR; assert (MODEL_DIR/"model.safetensors").is_file(); '
                 'import torchvision,open3d,cv2,numpy,scipy,sentence_transformers,timm,iopath,natsort; '
                 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print("Model identities and CUDA verified")')
        self.run([paths['main_python'], '-B', '-c', probe], env=env)
        self.check_unsam(paths['main_python'], env)
        self.run([paths['segmast3r_python'], '-B', '-c', 'from realsg.segmast3r_adapter import REPO; import sys; sys.path.insert(0,str(REPO)); import torch,huggingface_hub; assert str(torch.__version__)=="2.14.0+cu130"; assert huggingface_hub.__version__=="0.25.2"; from model_infer import MASt3RSegFeatInfer'], env=env)
        spatial = json.loads(Path(paths['spatial_boundary_config']).read_text())
        self.run([spatial['python'], '-B', '-c', 'import sys; sys.path.insert(0,' + repr(spatial['repository']) + '); import spatiallm,transformers,torch,torch_scatter; import spconv.pytorch; assert transformers.__version__=="4.46.1"; assert torch.cuda.is_available()'], env=env)
        self.run([paths['main_python'], '-B', '-c', 'import sys; sys.path.insert(0,' + repr(paths['aq3d_build']) + '); import torch,libsegmentator; assert callable(libsegmentator.segment_point)'], env=env)
        self.rope2d_ok()
        event('check', 'complete', paid_requests=0)

    def remove_old_registration(self, python):
        # Never remove packages, weights or a path file owned by another checkout.
        purelib = self.python_check(python, 'import sysconfig; print(sysconfig.get_path("purelib"))').strip()
        registration = Path(purelib) / 'realsg_sam2.pth'
        old_root = ROOT / 'realsg/script/thirdparty/sam2'
        if (not registration.is_symlink() and registration.is_file()
                and registration.read_bytes() == (str(old_root) + '\n').encode()):
            registration.unlink()
            event('unsam', 'removed_obsolete_registration')

    def check_unsam(self, python, env):
        self.run([python, '-B', '-c', 'from realsg.mask_source import assets,load_backend; assets(); load_backend()'], env=env)

    def upgrade_unsam(self):
        self.upstream_sources({'UnSAMv2': self.manifest['sources']['UnSAMv2']})
        spec = next(row for row in self.manifest['assets'] if row['path'] == 'unsam/unsam_plus.pt')
        installed = ROOT / '.realsg-local.json'
        config = json.loads(installed.read_text()) if installed.is_file() else None
        paths = config['paths'] if config else {}
        target = safe_target(self.assets, spec['path'])
        if not self.args.asset_root and paths.get('unsam_checkpoint'):
            target = Path(paths['unsam_checkpoint'])
        download(spec, target, self.records / 'downloads', offline=self.args.offline)
        configured = self.args.main_python or os.environ.get('REALSG_PYTHON') or paths.get('main_python')
        if configured:
            python = Path(configured).expanduser()
        else:
            candidates = (self.main, Path.home()/'miniconda3/envs/scannet-sg/bin/python', Path(sys.executable))
            python = next(p for p in candidates if p.is_file())
        if not python.is_file():
            raise InstallError('Missing main interpreter; pass --main-python /path/to/python')
        self.check_unsam(python, {'PYTHONPATH': str(ROOT/'realsg/script'), 'REALSG_UNSAM_CHECKPOINT': str(target)})
        self.remove_old_registration(python)
        if config and (paths.get('unsam_checkpoint') != str(target) or 'sam2_checkpoint' in paths):
            paths.pop('sam2_checkpoint', None)
            paths['unsam_checkpoint'] = str(target)
            atomic_json(installed, config)
        event('unsam', 'complete', checkpoint=str(target), imports_checked=True)

    def verify_installed_assets(self, paths):
        roots = {'unsam': Path(paths.get('unsam_checkpoint', self.assets / 'unsam/unsam_plus.pt')).parent,
                 'segmast3r': Path(paths['segmast3r_checkpoint']).parent,
                 'DAM': Path(paths['mirror_root']), 'dinov3': Path(paths['dinov3_root']),
                 'minilm': Path(paths['minilm_root']),
                 'SpatialLM': Path(json.loads(Path(paths['spatial_boundary_config']).read_text())['model_path']).parent}
        for spec in self.manifest['assets']:
            part = Path(spec['path'])
            if not verify_asset(roots[part.parts[0]] / Path(*part.parts[1:]), spec):
                raise InstallError('Installed asset failed integrity check: ' + spec['path'])

    def execute(self):
        if platform.system() != 'Linux' or platform.machine() not in {'x86_64', 'AMD64'}:
            raise InstallError('This installer supports Linux/WSL2 x86_64')
        if not (3, 10) <= sys.version_info[:2] <= (3, 12):
            raise InstallError('Use Python 3.10, 3.11 or 3.12')
        if self.args.plan:
            event('plan', 'complete', mask_model='UnSAMv2+', model_assets=len(self.manifest['assets']), stages=['sources', 'main/SegMASt3R environments', 'native reader, MV3DIS, proxy and optional Tk', 'SpatialLM environment', 'verified model downloads', 'AQ3D build', 'RoPE2D CUDA build', 'local configuration', 'checks'], model_download_bytes=sum(a['bytes'] for a in self.manifest['assets']), asset_root=str(self.assets), records=str(self.records))
            return
        self.records.mkdir(parents=True, exist_ok=True)
        (self.records / 'tmp').mkdir(exist_ok=True)
        with (self.records / 'install.lock').open('w') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise InstallError('Another installer owns this installation directory') from None
            with (self.records / 'install.log').open('a') as self.log:
                if self.args.check:
                    self.check()
                    return
                if self.args.unsam_only:
                    self.upgrade_unsam()
                    return
                if self.args.models_only:
                    self.sources()
                    self.model_assets()
                    return
                for key in ['REALSG_RESOURCE_BROKER', 'REALSG_SESSION_API_KEY', 'REALSG_GPT_API_KEY']:
                    self.env.pop(key, None)
                for tool in ['git', 'cmake', 'c++', 'g++']:
                    if not shutil.which(tool):
                        raise InstallError('Missing system dependency: ' + tool + '; see docs/INSTALLATION.md')
                cuda = Path(self.env.get('CUDA_HOME', '/usr/local/cuda'))
                if not shutil.which('nvcc', path=self.env.get('PATH')):
                    if not (cuda / 'bin/nvcc').is_file():
                        raise InstallError('CUDA development toolkit missing: set CUDA_HOME; see docs/INSTALLATION.md')
                    self.env['PATH'] = str(cuda / 'bin') + os.pathsep + self.env.get('PATH', '')
                if cuda.is_dir():
                    self.env['CUDA_HOME'] = str(cuda)
                self.python_check(sys.executable, 'import venv,ensurepip,ssl')
                if (self.records / 'state.json').is_file():
                    self.state = json.loads((self.records / 'state.json').read_text())
                self.sources()
                if self.main.exists() and self.seg.exists():
                    self.ensure_venv(self.seg, self.main, overlay=True)
                self.step('main_environment', [digest(ROOT / 'requirements.txt'), digest(ROOT / 'realsg/requirements-segmast3r.txt'), str(self.main)], self.main_environment, self.main_ok)
                self.runtime_checks(self.main, install=True)
                self.step('spatial_environment', [digest(ROOT / 'realsg/requirements-spatiallm.txt'), str(self.spatial)], self.spatial_environment, self.spatial_ok)
                self.model_assets()
                self.step('aq3d', [str(self.main), digest(ROOT / 'realsg/script/thirdparty/aq3d_segmentator/csrc/CMakeLists.txt')], self.compile_aq3d, self.aq3d_ok)
                self.ensure_venv(self.seg, self.main, overlay=True)
                gpu = self.python_check(self.main, 'import torch,json; print(json.dumps({"torch":str(torch.__version__),"devices":[torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]}))').strip()
                self.step('rope2d', [digest(ROOT / 'realsg/script/build_rope2d.py'), gpu, str(self.main)],
                          self.compile_rope2d, self.rope2d_ok)
                self.remove_old_registration(self.main)
                self.configure()
                self.check(runtime_checked=True)
                event('installation', 'complete', records=str(self.records), api_key_stored=False, next_step='Set service endpoint/model in .gpt-vision.local.json; start queues with --ask-api-key')

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--plan', action='store_true', help='Show the plan without writing or downloading')
    modes.add_argument('--check', action='store_true', help='Validate installation; no downloads or paid requests')
    modes.add_argument('--unsam-only', action='store_true', help='Install only the shared UnSAMv2+ frontend and checkpoint')
    modes.add_argument('--models-only', action='store_true', help='Download/verify model assets only')
    parser.add_argument('--no-viewer', action='store_true', help='Skip interactive Tcl/Tk preparation and checks on compute-only hosts')
    parser.add_argument('--offline', action='store_true', help='Require existing local sources, packages and models')
    parser.add_argument('--asset-root', help='Model directory; default is the existing script/thirdparty tree')
    parser.add_argument('--records', help='External logs, build directory, download partials and installation state')
    parser.add_argument('--main-python', help='Reuse an existing compatible main environment')
    parser.add_argument('--spatial-python', help='Reuse an existing compatible SpatialLM environment')
    parser.add_argument('--dam-checkpoint', help='Use an existing DAM latest.pth, verified against its pinned SHA256')
    parser.add_argument('--jobs', type=int, default=2, help='C++ build parallelism, default 2')
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 32:
        parser.error('--jobs must be between 1 and 32')
    try:
        Installer(args).execute()
    except KeyboardInterrupt:
        event('installation', 'interrupted', resume='Repeat the same command; completed stages and downloads are retained')
        return 130
    except (InstallError, OSError, ValueError, KeyError) as error:
        event('installation', 'incomplete', reason=redact(str(error)), resume='Correct the issue and repeat the same command')
        return 1
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
