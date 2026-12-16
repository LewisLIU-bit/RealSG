"""Sequential SSD workspaces with automatic final-product archiving."""
from __future__ import annotations
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

GIB=1024**3
WSL_EXE='/mnt/c/Windows/System32/wsl.exe'


def event(status, **values):
    print(json.dumps({'workspace':status,**values},ensure_ascii=False),flush=True)


def root_command(*command):
    if os.geteuid()==0:
        return subprocess.run(command,check=True,capture_output=True,text=True)
    distro=os.environ.get('WSL_DISTRO_NAME')
    if not distro or not Path(WSL_EXE).is_file():
        raise RuntimeError('WSL root mount helper unavailable')
    return subprocess.run([WSL_EXE,'-d',distro,'-u','root','--',*command],check=True,capture_output=True,text=True)


def ensure_archive_mount(path):
    """Repair a disconnected drive only before workers start; never force unmount."""
    import errno
    import re
    path=Path(path).absolute()
    if len(path.parts)<3 or not re.fullmatch(r'[a-z]',path.parts[2]) or path.parts[1]!='mnt':return
    mount=Path('/mnt')/path.parts[2]
    drive=path.parts[2].upper()+':'
    query=subprocess.run(['findmnt','--json','--mountpoint',str(mount),
        '-o','TARGET,SOURCE,FSTYPE'],capture_output=True,text=True)
    if query.returncode==0:
        info=json.loads(query.stdout)['filesystems']
        if len(info)==1 and info[0].get('target')==str(mount) and info[0].get('source')==drive and info[0].get('fstype') in {'9p','drvfs'}:
            return
        raise RuntimeError('Archive path is mounted from an unexpected source; local checkpoint retained')
    if query.returncode!=1:
        raise RuntimeError('Could not verify archive mount; local checkpoint retained: '+query.stderr.strip())
    try:
        mount.stat()
    except OSError as error:
        if error.errno not in {errno.ENODEV,errno.EINVAL,errno.EIO,errno.ESTALE}:raise
    nested=subprocess.check_output(['findmnt','-rn','-o','TARGET'],text=True).splitlines()
    if any(target.startswith(str(mount)+'/') for target in nested):
        raise RuntimeError('Archive mount has active child mounts; local checkpoint retained')
    root_command('mount','-t','drvfs',drive,str(mount))
    mount.stat()
    verified=subprocess.check_output(['findmnt','--json','--mountpoint',str(mount),
        '-o','TARGET,SOURCE,FSTYPE'],text=True)
    info=json.loads(verified)['filesystems']
    if len(info)!=1 or info[0].get('target')!=str(mount) or info[0].get('source')!=drive or info[0].get('fstype') not in {'9p','drvfs'}:
        raise RuntimeError('Archive remount verification failed; local checkpoint retained')
    event('archive_mount_ready',mount=str(mount),source=drive,fstype=info[0]['fstype'])


def filesystem(path):
    return subprocess.check_output(['findmnt','-T',str(path),'-n','-o','FSTYPE'],text=True).strip()


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):result.update(chunk)
    return result.hexdigest()


def tree_files(root):
    root=Path(root)
    if root.is_symlink():raise ValueError('Symbolic workspace root: '+str(root))
    result={}
    for base,dirs,names in os.walk(root,followlinks=False):
        for name in [*dirs,*names]:
            path=Path(base)/name
            if path.is_symlink():raise ValueError('Symbolic link in workspace: '+str(path))
        for name in names:
            path=Path(base)/name
            if not path.is_file():raise ValueError('Unexpected workspace entry: '+str(path))
            result[str(path.relative_to(root))]=path
    return result


def copy_verified(source,target,*,verify=True):
    """Verify working checkpoints; publish products on copier success only."""
    source,target=Path(source),Path(target)
    files=tree_files(source);target.mkdir(parents=True,exist_ok=True)
    existing=tree_files(target);expected={}
    if not verify:
        partials=[]
        for relative in set(existing)-set(files):
            path=Path(relative)
            original=str(path.with_name(path.name[1:-8])) if path.name.startswith('.') and path.name.endswith('.copying') else None
            if original not in files:raise ValueError('Unexpected files in archive staging')
            partials.append(existing[relative])
        for path in partials:path.unlink()
    from .frontend_export import _drvfs_windows_path
    native_target=_drvfs_windows_path(target)
    if native_target:
        import base64
        distro=os.environ.get('WSL_DISTRO_NAME')
        native_source=chr(92)*2+'wsl.localhost'+chr(92)+distro+str(source).replace('/',chr(92))
        payload=base64.b64encode(json.dumps([native_source,native_target]).encode()).decode()
        overwrite=' /IS /IT' if not verify else ''
        script="$p=ConvertFrom-Json ([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"+payload+"'))); & robocopy $p[0] $p[1] /E /COPY:D /DCOPY:D /R:1 /W:1 /MT:4 /NJH /NJS /NFL /NDL /NP"+overwrite+"; if ($LASTEXITCODE -ge 8) { exit $LASTEXITCODE }; exit 0"
        encoded=base64.b64encode(script.encode('utf-16-le')).decode()
        subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-EncodedCommand',encoded],check=True)
        if not verify:return
        actual=tree_files(target)
        for rel,path in files.items():
            if rel not in actual or digest(path)!=digest(actual[rel]):raise ValueError('Native copy verification failed: '+rel)
        for rel,path in actual.items():
            if rel not in files and path.name.startswith('.') and path.name.endswith('.copying'):
                original=str(Path(rel).with_name(path.name[1:-8]))
                if original in files and digest(target/original)==digest(files[original]):path.unlink()
        subprocess.run(['sync','-f',str(target)],check=True)
        return
    total=sum(p.stat().st_size for p in files.values());done=0;reported=time.monotonic()
    for relative,path in files.items():
        dest=target/relative;dest.parent.mkdir(parents=True,exist_ok=True)
        stat=path.stat()
        if verify and dest.is_file() and dest.stat().st_size==stat.st_size:
            expected[relative]=digest(path)
            if expected[relative]==digest(dest):
                done+=stat.st_size
                continue
        partial=dest.with_name('.'+dest.name+'.copying');value=hashlib.sha256()
        with path.open('rb') as src, partial.open('wb') as dst:
            for chunk in iter(lambda:src.read(8*1024*1024),b''):
                if verify:value.update(chunk)
                dst.write(chunk)
            dst.flush()
        after=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Source changed during copy: '+relative)
        if verify:
            expected[relative]=value.hexdigest()
            if digest(partial)!=expected[relative]:raise ValueError('Copy hash mismatch: '+relative)
        try:
            if verify:shutil.copystat(path,partial)
        except OSError as error:
            import errno
            from .frontend_export import _drvfs_windows_path
            if error.errno not in {errno.EPERM,errno.EOPNOTSUPP} or not _drvfs_windows_path(partial):raise
        os.replace(partial,dest)
        done+=stat.st_size
        if time.monotonic()-reported>30:
            event('copy_progress',percent=round(100*done/max(total,1),1),copied_gib=round(done/GIB,2),total_gib=round(total/GIB,2))
            reported=time.monotonic()
    subprocess.run(['sync','-f',str(target)],check=True)
    if not verify:return
    for relative,path in files.items():
        if digest(target/relative)!=expected[relative]:raise ValueError('Copy verification failed: '+relative)

def verify_product(root):
    from .product_format import PACKAGE_INDEX, package_manifest
    root=Path(root);public=json.loads((root/'product.json').read_text())
    value=package_manifest(root,public)
    files=tree_files(root)
    if (root/'product').exists() or not (root/'construction').is_dir():
        raise ValueError('Published product must keep construction/ and core assets at the scene root')
    declared={item.get('path') for item in value['files'] if isinstance(item,dict)}
    core={'source_rgb.ply','VISUALIZE.md','visualization_config.json'}
    if (not core.issubset(declared)
            or not any(name.startswith('instance_cloud') and name.endswith('.ply') for name in declared)
            or not any(name.startswith('topology_map') and name.endswith('.json') for name in declared)):
        raise ValueError('Product is missing required scene-root assets')
    if any(name.startswith('product/') for name in declared):
        raise ValueError('Nested product/ paths are not valid in a published scene')
    manifest_name=PACKAGE_INDEX if 'construction' in public else 'product.json'
    if set(files) != declared | {manifest_name}:
        raise ValueError('Published scene contains undeclared files or is missing declared assets')
    for item in value['files']:
        rel=Path(item['path']);target=root/rel
        if rel.is_absolute() or not target.resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe product path')
        if not target.is_file() or digest(target)!=item['sha256']:raise ValueError('Changed product asset: '+str(target))
    return public


def move_directory(source,destination):
    from .frontend_export import _publish_no_replace
    _publish_no_replace(Path(source),Path(destination))


def remove_directory(path):
    """Remove a directory on either ext4 or a Windows drive mount."""
    path = Path(path)
    if not path.exists():
        return
    if path.is_symlink() or path==path.parent:
        raise ValueError('Unsafe workspace cleanup')
    from .frontend_export import _drvfs_windows_path
    native=_drvfs_windows_path(path)
    if native:
        import base64
        payload=base64.b64encode(json.dumps(native).encode()).decode('ascii')
        script=("$ErrorActionPreference='Stop'; $target=ConvertFrom-Json "
                "([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('"+payload+"'))); "
                "$target=[IO.Path]::GetFullPath($target); "
                "if ($target.TrimEnd([char]92) -eq [IO.Path]::GetPathRoot($target).TrimEnd([char]92)) { throw 'Unsafe cleanup root' }; "
                "Remove-Item -LiteralPath $target -Recurse -Force -ErrorAction Stop")
        encoded=base64.b64encode(script.encode('utf-16-le')).decode('ascii')
        subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe',
                        '-NoProfile','-NonInteractive','-EncodedCommand',encoded],check=True)
    else:
        shutil.rmtree(path)


def relocate_viewer(product,source,destination):
    """Retarget only viewer metadata in a copied, verified closed product."""
    product,source,destination=map(Path,(product,source,destination))
    from .product_format import PACKAGE_INDEX, package_manifest
    public=verify_product(product)
    manifest=package_manifest(product,public)
    for name in ('visualization_config.json','VISUALIZE.md'):
        path=product/name
        if not path.is_file():continue
        value=path.read_text()
        value=value.replace(str(source),str(destination))
        path.write_text(value)
        for row in manifest['files']:
            if row['path']==name:
                row['sha256']=digest(path);row['bytes']=path.stat().st_size
    if isinstance(manifest.get('storage'),dict):manifest['storage']['bytes']=sum(row.get('bytes',0) for row in manifest['files'])
    index=PACKAGE_INDEX if 'construction' in public else 'product.json'
    existing=json.loads((product/index).read_text())
    if isinstance(existing.get('files'),dict):
        manifest={'files':{row['path']:row['sha256'] for row in manifest['files']}}
    (product/index).write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    verify_product(product)

def publication_paths(destination):
    """Keep temporary directories outside the collection of scene products."""
    destination=Path(destination).absolute()
    key=destination.name+'_'+hashlib.sha256(str(destination).encode()).hexdigest()[:12]
    root=destination.parent.parent/'archive-workspaces'/destination.parent.name/key
    if root.is_relative_to(destination.parent):
        raise ValueError('Publication workspace must be outside the product collection')
    for path in (root,*root.parents):
        if path.is_symlink():raise ValueError('Symbolic publication workspace')
    return root/'staging',root/'previous-work'


def archive_product(source,destination,replace_work=False):
    source,destination=Path(source),Path(destination)
    manifest=verify_product(source)
    from .product_format import PACKAGE_INDEX
    package_path=source/PACKAGE_INDEX if 'construction' in manifest else source/'product.json'
    package=json.loads(package_path.read_text())
    def same_product(root):
        public=json.loads((root/'product.json').read_text())
        index=root/PACKAGE_INDEX if 'construction' in public else root/'product.json'
        return public==manifest and json.loads(index.read_text())==package
    staging,retired=publication_paths(destination)
    staging.parent.mkdir(parents=True,exist_ok=True)
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.is_symlink():raise ValueError('Symbolic publication destination')
    # Resume old versions without leaving their dot-prefixed siblings beside
    # finished scenes. Directory moves preserve all interrupted work.
    for old,new in ((destination.with_name('.'+destination.name+'.archive-staging'),staging),
                    (destination.with_name('.'+destination.name+'.previous-work'),retired)):
        if old.is_symlink() or new.is_symlink():raise ValueError('Symbolic publication workspace')
        if old.exists():
            if new.exists():raise FileExistsError('Both legacy and current publication workspaces exist')
            move_directory(old,new)
    if destination.exists() and (destination/'product.json').is_file():
        if not same_product(destination):
            raise FileExistsError('Different product exists: '+str(destination))
        if retired.exists():remove_directory(retired)
        return
    if (staging/'product.json').is_file():
        try:staged_matches=same_product(staging)
        except (FileNotFoundError,json.JSONDecodeError):staged_matches=None
        if staged_matches is False:
            raise ValueError('Different product in archive staging')
    receipt=staging.parent/'copied.json'
    binding={'source':str(source.absolute()),'destination':str(destination.absolute()),
             'manifest_sha256':digest(source/'product.json'),'copy_verification':'copier_exit_status'}
    if 'construction' in manifest:
        binding['package_sha256']=digest(package_path)
    copied=False
    if receipt.is_file():
        try:copied=json.loads(receipt.read_text())==binding and staging.is_dir()
        except json.JSONDecodeError:pass
    if not copied:
        event('archive_copy',destination=str(destination),staging=str(staging))
        copy_verified(source,staging,verify=False)
        temp=receipt.with_suffix('.tmp')
        temp.write_text(json.dumps(binding,ensure_ascii=False)+'\n');os.replace(temp,receipt)
    if retired.exists() and destination.exists():raise FileExistsError('Prior publication needs recovery: '+str(retired))
    if destination.exists():
        if not replace_work:raise FileExistsError(destination)
        move_directory(destination,retired)
    try:
        # Successful copying publishes directly, with no E-drive hash pass.
        move_directory(staging,destination)
    except BaseException:
        if retired.exists() and not destination.exists():move_directory(retired,destination)
        raise
    if retired.exists():remove_directory(retired)
    event('archive_published',destination=str(destination),copy_verification='copier_exit_status')


def recover_segmentation(repo,output):
    build=output/'construction/build';preflight=build/'execution/segmentation_preflight.json'
    if not (build/'segmentation').exists() or not preflight.is_file() or (build/'execution/segmentation.json').exists():return
    spec=importlib.util.spec_from_file_location('_workspace_pipeline',repo/'realsg/script/realsg/stages/pipeline.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    expected=json.loads(preflight.read_text())['binding']
    current=module.asset(repo/'realsg/script/realsg/frontends/mv3dis_run.py')
    if expected.get('worker')!=current:
        raise ValueError('Interrupted segmentation code changed; explicitly restart segmentation; do not edit SHA allowlists')
    from .run_lock import acquire_build_lock
    lock=acquire_build_lock(build)
    try:
        module.recover_interrupted_segmentation('segmentation',build,build/'execution',
            [build/'segmentation/min200/instance_labels.npy',build/'segmentation/min200/proposal_manifest.json'],expected)
    finally:lock.close()


def recover_coarse_export(output,recovery):
    """Quarantine only known unpaid, unpublished coarse export files."""
    build=Path(output)/'construction/build';folder=build/'coarse_objects';records=build/'execution'
    if not folder.exists() or (records/'coarse_objects.json').exists():return
    if (folder/'completion.json').exists():
        from .stages.coarse_objects import validate_objects
        validate_objects(build/'final_object_refinement/native',folder)
    preflight=records/'coarse_objects_preflight.json'
    if not preflight.is_file():raise ValueError('Coarse export has no bound preflight')
    binding=json.loads(preflight.read_text())['binding']
    for row in [binding['worker'],*binding.get('inputs',[])]:
        if digest(row['path'])!=row['sha256']:raise ValueError('Coarse export input changed: '+row['path'])
    allowed={'instance_cloud_coarse_objects.ply','topology_map_coarse_objects.json','coarse_objects.npz','domain.json','completion.json'}
    files=tree_files(folder)
    if not set(files)<=allowed:raise ValueError('Unknown coarse export files; preserving workspace')
    if not files:return
    recovery=Path(recovery);recovery.mkdir(parents=True,exist_ok=True)
    target=recovery/('coarse_objects_'+str(time.time_ns()))
    folder.rename(target)
    event('recovered_unpublished_coarse_export',preserved=str(target),gpt_calls=0)

def backing_capacity():
    """Allocated nonsparse VHD blocks freed by prior scenes can be reused."""
    home=shutil.disk_usage('/home');host=shutil.disk_usage('/mnt/d')
    reusable=0
    try:
        distro=os.environ.get('WSL_DISTRO_NAME','').replace("'","''")
        script=r"& { $r=Get-ChildItem HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss | Get-ItemProperty | Where-Object DistributionName -eq '"+distro+"'; $p=Join-Path $r.BasePath 'ext4.vhdx'; $f=Get-Item -LiteralPath $p; if (($f.Attributes -band [IO.FileAttributes]::SparseFile) -eq 0) { $f.Length } }"
        result=subprocess.run(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',script],capture_output=True,text=True,timeout=15,check=True)
        allocated=int(result.stdout.strip())
        reusable=max(0,allocated-home.used-8*GIB)
    except (OSError,ValueError,subprocess.SubprocessError):pass
    return min(home.free,host.free+reusable),host.free,reusable


def _matched_checkpoint(build):
    """Only discount completed matching work for an intact local checkpoint."""
    try:
        record=json.loads((build/'execution/fine_match.json').read_text())
        if record['exit_code']!=0:return False
        outputs={Path(r['path']).name:r for r in record['outputs']}
        for name in ('matching_audit.json','match_completion.json','assignment_drafts.json'):
            item=outputs[name];path=build/'hierarchy'/name
            if path.stat().st_size!=item['size'] or path.is_symlink():return False
            digest=hashlib.sha256()
            with path.open('rb') as fh:
                for data in iter(lambda:fh.read(1024**2),b''):digest.update(data)
            if digest.hexdigest()!=item['sha256']:return False
        return json.loads((build/'hierarchy/match_completion.json').read_text())['status']=='complete'
    except (OSError,ValueError,KeyError,TypeError):return False


def storage_budget(output,copy_needed=True):
    files=tree_files(output);copy_bytes=sum(p.stat().st_size for p in files.values()) if copy_needed else 0
    manifest=output/'construction/input/capture_manifest.json'
    frames=len(json.loads(manifest.read_text())['frames'])
    points_file=output/'construction/build/superpoints.npy';points=0
    if points_file.is_file():
        import numpy as np
        points=len(np.load(points_file,mmap_mode='r',allow_pickle=False))
    # Already materialized frame-by-point evidence is accounted for in disk usage.
    matched=not copy_needed and _matched_checkpoint(output/'construction/build')
    estimate=max(80*GIB,(0 if matched else points*frames*40)+20*GIB)
    free,host,reusable=backing_capacity()
    required=copy_bytes+estimate+20*GIB
    event('space_check',matching_complete=matched,copy_gib=round(copy_bytes/GIB,2),compute_estimate_gib=round(estimate/GIB,2),
          host_available_gib=round(host/GIB,2),reusable_ext4_gib=round(reusable/GIB,2),required_gib=round(required/GIB,2))
    if required>free:raise OSError('Insufficient host D disk space; no worker started')

class SceneWorkspace:
    def __init__(self,repo,output,work_root):
        self.repo,self.output,self.work_root=map(Path,(repo,output,work_root))
        self.work_root.mkdir(parents=True,exist_ok=True)
        if filesystem(self.work_root)!='ext4':raise ValueError('Work root must be WSL ext4')
        key=hashlib.sha256(str(self.output).encode()).hexdigest()[:12]
        self.local=self.work_root/(self.output.name+'_'+key);self.local.mkdir(exist_ok=True)
        self.state=self.local/'workspace.json';self.slot=self.local/'scene';self.product=self.local/'product'
        self.mount=self.output/'construction';self.bound=False
        if self.state.exists():
            if json.loads(self.state.read_text()).get('output')!=str(self.output):raise ValueError('Foreign workspace')
        else:
            if any(self.local.iterdir()):raise ValueError('Unbound nonempty workspace')
            self.mark('created')

    def mark(self,phase):
        temp=self.state.with_suffix('.tmp');temp.write_text(json.dumps({'output':str(self.output),'phase':phase}))
        os.replace(temp,self.state)

    def prepare(self):
        if json.loads(self.state.read_text())['phase']=='created':
            recover_segmentation(self.repo,self.output);storage_budget(self.output)
            event('copying_to_ext4',source=str(self.output),work=str(self.slot))
            copy_verified(self.output,self.slot);self.mark('ready')
            if (self.output/'construction').is_dir() and not (self.output/'product.json').is_file():
                # The verified ext4 copy now owns this incomplete checkpoint;
                # remove its E-drive duplicate so E remains publication-only.
                shutil.rmtree(self.output)
        else:storage_budget(self.slot,copy_needed=False)
        self.output.mkdir(parents=True,exist_ok=True);self.mount.mkdir(exist_ok=True)
        (self.slot/'construction').mkdir(exist_ok=True)
        if os.path.ismount(self.mount):
            if filesystem(self.mount)!='ext4' or not os.path.samefile(self.mount,self.slot/'construction'):raise RuntimeError('Foreign construction mount')
            root_command('umount',str(self.mount))
        root_command('mount','--bind',str(self.slot/'construction'),str(self.mount));self.bound=True
        if filesystem(self.mount)!='ext4' or not os.path.samefile(self.mount,self.slot/'construction'):
            self.close();raise RuntimeError('Construction bind verification failed')
        recover_coarse_export(self.output,self.mount/'build/.workspace-recovery')
        event('ready',output=str(self.output),physical_work=str(self.slot),filesystem='ext4')

    def close(self):
        if self.bound:
            root_command('umount',str(self.mount));self.bound=False

    def cleanup(self):
        if self.bound or self.local.is_symlink() or self.local.parent!=self.work_root:raise ValueError('Unsafe workspace cleanup')
        shutil.rmtree(self.local)


def published_copy_receipt(destination):
    """Trust a completed copier receipt bound to the two small manifests."""
    destination=Path(destination)
    staging,_=publication_paths(destination)
    receipt=staging.parent/'copied.json'
    if destination.is_symlink() or not (destination/'product.json').is_file() or not receipt.is_file():
        return False
    try:
        saved=json.loads(receipt.read_text())
        if (saved.get('destination')!=str(destination.absolute())
                or saved.get('copy_verification')!='copier_exit_status'
                or saved.get('manifest_sha256')!=digest(destination/'product.json')):
            return False
        if 'package_sha256' in saved:
            from .product_format import PACKAGE_INDEX
            if saved['package_sha256']!=digest(destination/PACKAGE_INDEX):return False
        return True
    except (OSError,ValueError):return False


def _workspace_lock(work_root, inherited_fd):
    path = work_root / '.workspace.lock'
    if inherited_fd is None:
        lock = path.open('a+')
    else:
        if not os.path.samestat(os.fstat(inherited_fd), path.stat()):
            raise ValueError('Mismatched queue workspace lock')
        lock = os.fdopen(inherited_fd, 'a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return lock


def run_serial(scenes,*,repo,work_root,archive_root,run_one,packaged,max_frames=None,
               inherited_fd=None,queue_outputs=()):
    work_root,archive_root=Path(work_root),Path(archive_root)
    work_root.mkdir(parents=True,exist_ok=True);archive_root.mkdir(parents=True,exist_ok=True)
    lock=_workspace_lock(work_root,inherited_fd)
    failure=0
    try:
        for index,(inp,out) in enumerate(scenes):
            if out.is_relative_to(archive_root):destination=out
            else:destination=archive_root/out.parent.name/out.name
            event('scene',index=index+1,total=len(scenes),scene=inp.name)
            if out==destination and published_copy_receipt(destination):
                event('already_archived',destination=str(destination),copy_verification='copier_exit_status')
                continue
            if packaged(out):
                relocation=work_root/('.relocate-'+out.name)
                if out!=destination:
                    copy_verified(out,relocation)
                    relocate_viewer(relocation,out,destination)
                    archive_product(relocation,destination)
                    shutil.rmtree(out)
                    shutil.rmtree(relocation)
                else:verify_product(out)
                key=out.name+'_'+hashlib.sha256(str(out).encode()).hexdigest()[:12]
                prior=work_root/key
                if (prior/'workspace.json').is_file():
                    if json.loads((prior/'workspace.json').read_text()).get('output')!=str(out):raise ValueError('Foreign workspace state')
                    if os.path.ismount(out/'construction'):raise ValueError('Active construction mount')
                    if prior.is_symlink():raise ValueError('Symbolic workspace')
                    shutil.rmtree(prior)
                event('archived',destination=str(destination));continue
            if destination!=out and packaged(destination):
                event('already_archived',destination=str(destination));continue
            expected_key=out.name+'_'+hashlib.sha256(str(out).encode()).hexdigest()[:12]
            local_manifest=work_root/expected_key/'scene/construction/input/capture_manifest.json'
            if not (out/'construction/input/capture_manifest.json').is_file() and not local_manifest.is_file():
                check = ['bash',str(repo/'run_realsg.sh'),'--input',str(inp),'--output',str(out),'--check-inputs']
                if max_frames is not None:
                    check.extend(['--max-frames',str(max_frames)])
                subprocess.run(check,check=True)
            # Failed, unmounted slots remain available for an explicit resume.
            # Unknown, active and interrupted slots still block the next scene.
            foreign=[]
            for slot in work_root.iterdir():
                if slot.name==expected_key or not (slot/'workspace.json').is_file():continue
                state=json.loads((slot/'workspace.json').read_text())
                prior_out=Path(state['output'])
                prior_key=prior_out.name+'_'+hashlib.sha256(str(prior_out).encode()).hexdigest()[:12]
                if (inherited_fd is not None and prior_out in queue_outputs and slot.name==prior_key
                        and not slot.is_symlink() and prior_out!=out):
                    continue
                if (state.get('phase')=='failed_checkpoint' and prior_out.is_absolute()
                        and slot.name==prior_key and not slot.is_symlink() and prior_out!=out
                        and not os.path.ismount(prior_out/'construction')
                        and (slot/'scene/construction/input/capture_manifest.json').is_file()):
                    continue
                foreign.append(slot)
            if foreign:
                event('blocked',reason='Earlier scene retains a workspace; resume it first',checkpoint=str(foreign[0]))
                return failure or 1
            workspace=SceneWorkspace(repo,out,work_root)
            try:
                if not workspace.product.exists():
                    workspace.prepare()
                    old_archive=os.environ.get('REALSG_ARCHIVE_DESTINATION')
                    os.environ['REALSG_ARCHIVE_DESTINATION']=str(destination)
                    old=os.environ.get('REALSG_LOCAL_PRODUCT_OUTPUT')
                    os.environ['REALSG_LOCAL_PRODUCT_OUTPUT']=str(workspace.product)
                    try:code=run_one([(inp,out)])
                    finally:
                        if old_archive is None:os.environ.pop('REALSG_ARCHIVE_DESTINATION',None)
                        else:os.environ['REALSG_ARCHIVE_DESTINATION']=old_archive
                        if old is None:os.environ.pop('REALSG_LOCAL_PRODUCT_OUTPUT',None)
                        else:os.environ['REALSG_LOCAL_PRODUCT_OUTPUT']=old
                    workspace.close()
                    if code in {130,143}:return code
                    if code:
                        failure=failure or code
                        # Keep incomplete work on the ext4 workspace. E is only a
                        # publication target for a verified, closed product.
                        workspace.mark('failed_checkpoint')
                        event('failure_isolated',scene=inp.name,exit_code=code,
                              checkpoint=str(workspace.slot),filesystem='ext4')
                        continue
                archive_product(workspace.product,destination,replace_work=destination==out)
                if destination!=out:
                    # Original path contains a copied frozen work tree; product
                    # closure was checked independently before removing it.
                    shutil.rmtree(out)
                workspace.cleanup();event('archived',destination=str(destination))
            except Exception as error:
                event('failed',scene=inp.name,error_type=type(error).__name__,error=str(error),checkpoint=str(workspace.local))
                return failure or 1
            finally:workspace.close()
    finally:lock.close()
    return failure


def native_scene_paths(work_root, destination):
    """Stable SSD checkpoint location; the public output remains the archive."""
    destination = Path(destination).resolve()
    key = destination.name + '_' + hashlib.sha256(str(destination).encode()).hexdigest()[:12]
    local = Path(work_root).resolve() / key
    return local, local / 'scene'


def _separate_paths(left, right):
    return not (left.is_relative_to(right) or right.is_relative_to(left))


def _native_storage_check(work_root, archive_root):
    free = shutil.disk_usage(work_root).free
    event('space_check', work_available_gib=round(free/GIB, 2),
          archive_available_gib=round(shutil.disk_usage(archive_root).free/GIB, 2),
          reserve_gib=20)
    if free < 20*GIB:
        raise OSError('Less than 20 GiB free on the work disk; checkpoint retained')


def run_native_serial(scenes, *, repo, work_root, archive_root, run_one, packaged, inherited_fd=None):
    """Run on a writable data SSD, then publish to HDD; never mount as root."""
    repo, work_root, archive_root = map(lambda p: Path(p).resolve(),
                                       (repo, work_root, archive_root))
    if not _separate_paths(work_root, archive_root):
        raise ValueError('Work and archive directories must be separate')
    for root in (work_root, archive_root):
        if not _separate_paths(root, repo):
            raise ValueError('Work and archive directories must be outside the repository')
    for inp, destination in scenes:
        if destination == archive_root or not destination.is_relative_to(archive_root):
            raise ValueError('Scene OUTPUT must be a scene directory under --archive-root')
        if not _separate_paths(inp, work_root) or not _separate_paths(inp, archive_root):
            raise ValueError('Raw input, work and archive directories must be separate')
    work_root.mkdir(parents=True, exist_ok=True)
    archive_root.mkdir(parents=True, exist_ok=True)
    lock = _workspace_lock(work_root,inherited_fd)
    try:
        for index, (inp, destination) in enumerate(scenes):
            local, slot = native_scene_paths(work_root, destination)
            state = local / 'workspace.json'
            binding = {'input': str(inp), 'output': str(destination), 'work': str(slot)}
            for path in (local, slot, state):
                if path.is_symlink():
                    raise ValueError('Symbolic native workspace')
            if state.exists():
                prior = json.loads(state.read_text())
                if any(prior.get(k) != v for k, v in binding.items()):
                    raise ValueError('Foreign native workspace; checkpoint retained')
            elif local.exists() and any(local.iterdir()):
                raise ValueError('Unbound nonempty native workspace')
            if (not slot.exists() or (state.exists() and prior.get('phase') == 'archived')) and published_copy_receipt(destination):
                if slot.exists():remove_directory(slot)
                event('already_archived', destination=str(destination))
                continue
            if not slot.exists() and (destination / 'product.json').is_file():
                if packaged(destination):
                    event('already_archived', destination=str(destination))
                    continue
            if destination.exists() and not (destination / 'product.json').is_file():
                raise FileExistsError('Unfinished/foreign archive output; retain it: ' + str(destination))
            local.mkdir(exist_ok=True)

            def mark(phase):
                temp = state.with_suffix('.tmp')
                temp.write_text(json.dumps({**binding, 'phase': phase}) + '\n')
                os.replace(temp, state)

            _native_storage_check(work_root, archive_root)
            event('scene', index=index+1, total=len(scenes), scene=inp.name,
                  output=str(destination), physical_work=str(slot))
            mark('running')
            try:
                if not packaged(slot):
                    old = os.environ.get('REALSG_ARCHIVE_DESTINATION')
                    os.environ['REALSG_ARCHIVE_DESTINATION'] = str(destination)
                    try:
                        code = run_one([(inp, slot)])
                    finally:
                        if old is None:
                            os.environ.pop('REALSG_ARCHIVE_DESTINATION', None)
                        else:
                            os.environ['REALSG_ARCHIVE_DESTINATION'] = old
                    if code:
                        mark('failed_checkpoint')
                        event('failure_isolated', scene=inp.name, exit_code=code,
                              checkpoint=str(slot), output=str(destination))
                        return code
                    if not packaged(slot):
                        raise ValueError('Worker exited without a complete product; checkpoint retained')
                mark('archiving')
                archive_product(slot, destination)
                mark('archived')
                remove_directory(slot)
                event('archived', destination=str(destination))
            except Exception as error:
                event('failed', scene=inp.name, error_type=type(error).__name__,
                      error=str(error), checkpoint=str(slot))
                return 1
    finally:
        lock.close()
    return 0
