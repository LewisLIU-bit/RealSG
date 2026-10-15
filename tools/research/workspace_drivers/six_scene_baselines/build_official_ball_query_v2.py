"""Build only official PyTorch3D BallQuery for an isolated MaskClustering adapter."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import traceback
import urllib.request

COMMIT = '88e182f989c80836f4bd744e0d9cb1852762ce01'
ROOT = Path('/home/lewisliu/baselines/maskclustering_official_ballquery')
WORK = Path('/mnt/c/Users/22174/Documents/codex/2026-10-03/nin/v20_work')
FILES = ['LICENSE', 'pytorch3d/csrc/ball_query/ball_query.h',
         'pytorch3d/csrc/ball_query/ball_query_cpu.cpp', 'pytorch3d/csrc/ball_query/ball_query.cu',
         'pytorch3d/csrc/utils/pytorch3d_cutils.h', 'pytorch3d/ops/ball_query.py']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resume-after-ninja', action='store_true')
    args = parser.parse_args()
    if ROOT.exists() and not args.resume_after_ninja:
        raise RuntimeError('Prior BallQuery build exists; inspect success/failure before any repeat')
    ROOT.mkdir(parents=True, exist_ok=args.resume_after_ninja)
    service = WORK / ('six_scene_runtime/maskclustering_ballquery_ninja_recovery' if args.resume_after_ninja
                      else 'six_scene_runtime/maskclustering_ballquery')
    prior = None
    if args.resume_after_ninja:
        prior_path = WORK / 'six_scene_runtime/maskclustering_ballquery/build_receipt.json'
        prior = json.loads(prior_path.read_text())
        assert not prior['complete'] and 'Ninja is required' in prior['failure']['message']
        assert all(sha(ROOT / row['path']) == row['sha256'] for row in prior['files'])
    service.mkdir(parents=True, exist_ok=False)
    receipt = dict(schema='eviscene.official_PyTorch3D_ballquery_build.v1', complete=False,
                   started_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   official_repository='facebookresearch/pytorch3d', commit=COMMIT,
                   scope='Only official CPU/CUDA BallQuery function and thin bindings; not the whole PyTorch3D library',
                   method_parameters_changed=False, model_or_GT_or_API_used=False, files=[])
    (service / 'service.pid').write_text(str(os.getpid()) + '\n')
    try:
        for name in ([] if prior else FILES):
            url = 'https://raw.githubusercontent.com/facebookresearch/pytorch3d/' + COMMIT + '/' + name
            request = urllib.request.Request(url, headers={'User-Agent': 'EviScene-baseline-reproduction'})
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read(1024 * 1024 + 1)
            if len(payload) > 1024 * 1024:
                raise ValueError('Unexpectedly large source')
            path = ROOT / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            receipt['files'].append(dict(path=name, bytes=len(payload), sha256=sha(path)))
        if prior:
            receipt['files'] = prior['files']
            receipt['prior_ninja_failure_sha256'] = sha(prior_path)
            receipt['sources_redownloaded'] = False
        binding = ROOT / 'binding.cpp'
        binding.write_text('#include <torch/extension.h>\n#include "ball_query/ball_query.h"\n'
                           'PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {m.def("ball_query", &BallQuery);}\n')
        os.environ['CUDA_HOME'] = '/usr/local/cuda'
        os.environ['TORCH_CUDA_ARCH_LIST'] = '12.0'
        os.environ['MAX_JOBS'] = '1'
        os.environ['PATH'] = '/home/lewisliu/baselines/mv3dis-env/bin:/usr/local/cuda/bin:' + os.environ.get('PATH', '')
        import torch
        from torch.utils.cpp_extension import load
        build = ROOT / 'build'; build.mkdir(exist_ok=bool(prior))
        module = load(name='eviscene_official_ballquery_88e182f',
                      sources=[str(binding), str(ROOT / FILES[2]), str(ROOT / FILES[3])],
                      extra_include_paths=[str(ROOT / 'pytorch3d/csrc')],
                      extra_cflags=['-O2', '-DWITH_CUDA'],
                      extra_cuda_cflags=['-O2', '-DWITH_CUDA'],
                      build_directory=str(build), verbose=True)
        cases = []
        torch.manual_seed(19)
        for batch, n, m, k, radius in [(1, 15, 23, 20, .03), (2, 21, 31, 6, .2),
                                       (3, 11, 7, 20, 2), (1, 1, 1, 20, .03)]:
            p1 = torch.randn(batch, n, 3, dtype=torch.float32) * .1
            p2 = torch.randn(batch, m, 3, dtype=torch.float32) * .1
            p2[:, 0] = p1[:, 0]
            if m > 1:
                p2[:, 1] = p1[:, 0]
            l1 = torch.tensor([max(1, n - i * 2) for i in range(batch)], dtype=torch.int64)
            l2 = torch.tensor([max(1, m - i * 3) for i in range(batch)], dtype=torch.int64)
            for skip in (False, True):
                cpu_idx, cpu_dist = module.ball_query(p1, p2, l1, l2, k, radius, skip)
                idx, dist = module.ball_query(p1.cuda(), p2.cuda(), l1.cuda(), l2.cuda(), k, radius, skip)
                torch.cuda.synchronize()
                assert torch.equal(cpu_idx, idx.cpu())
                torch.testing.assert_close(cpu_dist, dist.cpu(), rtol=1e-5, atol=1e-7)
                if n > int(l1[-1]):
                    assert (idx[-1, int(l1[-1]):] == -1).all()
                cases.append(dict(batch=batch, n=n, m=m, k=k, radius=radius, skip=skip,
                                  exact_indices=True, distances_max_error=float((cpu_dist - dist.cpu()).abs().max())))
        receipt.update(complete=True, torch=str(torch.__version__), CUDA=str(torch.version.cuda),
                       device=torch.cuda.get_device_name(), tests=cases,
                       strict_native_neighbor_order_and_padding_verified=True,
                       binding_sha256=sha(binding), binary_path=module.__file__, binary_sha256=sha(module.__file__),
                       no_backward_or_training_claim=True)
    except Exception as exc:
        receipt['failure'] = dict(type=type(exc).__name__, message=str(exc))
        (service / 'traceback.log').write_text(traceback.format_exc())
    (service / 'build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (service / 'service.exit').write_text('0\n' if receipt['complete'] else '1\n')
    print(json.dumps({key: value for key, value in receipt.items() if key != 'files'}), flush=True)
    return 0 if receipt['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
