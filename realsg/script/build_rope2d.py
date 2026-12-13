#!/usr/bin/env python3
"""Build and validate SegMASt3R RoPE2D outside the upstream checkout."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "realsg/script/thirdparty/segmast3r/mast3r_src/dust3r/croco/models/curope"

def write_if_changed(path, text):
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)

def run(argv, **kwargs):
    subprocess.run(list(map(str, argv)), check=True, **kwargs)

def compiler_version(home):
    nvcc = Path(home) / "bin/nvcc"
    if not nvcc.is_file():
        return None
    result = subprocess.run([str(nvcc), "--version"], text=True, capture_output=True)
    match = re.search(r"release (\d+)\.(\d+)", result.stdout)
    return tuple(map(int, match.groups())) if result.returncode == 0 and match else None

def toolkit(torch, offline):
    expected = tuple(map(int, torch.version.cuda.split(".")[:2]))
    purelib = Path(sysconfig.get_path("purelib"))
    candidates = [os.environ.get("CUDA_HOME"), f"/usr/local/cuda-{torch.version.cuda}",
                  "/usr/local/cuda", str(purelib / "nvidia/cu13")]
    nvcc = shutil.which("nvcc")
    if nvcc:
        candidates.append(str(Path(nvcc).resolve().parents[1]))
    for candidate in candidates:
        if candidate and compiler_version(candidate) == expected:
            return Path(candidate)
    if expected != (13, 0) or offline:
        raise RuntimeError(f"CUDA {torch.version.cuda} compiler required; set CUDA_HOME to a matching toolkit")
    # NVIDIA's scoped compiler wheels do not change the host CUDA installation.
    run([sys.executable, "-B", "-m", "pip", "install",
         "cuda-toolkit[nvcc,cccl]==13.0.3"])
    candidate = purelib / "nvidia/cu13"
    if compiler_version(candidate) != expected:
        raise RuntimeError("Installed CUDA compiler does not match PyTorch")
    return candidate

def scoped_toolkit(home, records):
    # Keep wheel linker aliases and glibc compatibility outside vendor packages.
    scoped = records / "build/rope2d/cuda"
    for name in ("include/crt", "lib64"):
        (scoped / name).mkdir(parents=True, exist_ok=True)
    for directory, target in ((home, scoped), (home / "include", scoped / "include"),
                               (home / "include/crt", scoped / "include/crt")):
        for source in directory.iterdir():
            if directory == home and source.name in {"include", "lib", "lib64"}:
                continue
            destination = target / source.name
            if destination == scoped / "include/crt/math_functions.h":
                continue
            if not os.path.lexists(destination):
                destination.symlink_to(source)
    lib = home / "lib64"
    if not lib.is_dir():
        lib = home / "lib"
    for source in lib.iterdir():
        destination = scoped / "lib64" / source.name
        if not os.path.lexists(destination):
            destination.symlink_to(source)
    alias = scoped / "lib64/libcudart.so"
    if not alias.exists():
        candidates = sorted(lib.glob("libcudart.so.*"))
        if not candidates:
            raise RuntimeError("CUDA runtime linker library missing")
        alias.symlink_to(candidates[0])
    header = home / "include/crt/math_functions.h"
    text = header.read_text()
    version = os.confstr("CS_GNU_LIBC_VERSION") or ""
    match = re.search(r"glibc (\d+)\.(\d+)", version)
    if match and tuple(map(int, match.groups())) >= (2, 41):
        text = re.sub(r"(extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ (?:double|float)\s+rsqrtf?\((?:double|float) x\));",
                      r"\1 noexcept(true);", text)
    write_if_changed(scoped / "include/crt/math_functions.h", text)
    return scoped

def extension_from(build):
    import importlib.machinery
    for suffix in importlib.machinery.EXTENSION_SUFFIXES:
        path = build / ("curope" + suffix)
        if path.is_file():
            return path
    raise RuntimeError("Compiled curope extension missing: " + str(build))

def validate(build):
    import torch
    torch.manual_seed(20261213)
    extension = extension_from(build)
    spec = importlib.util.spec_from_file_location("curope", extension)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules["curope"] = module
    wrapper_spec = importlib.util.spec_from_file_location("realsg_curope_wrapper", SOURCE / "curope2d.py")
    wrapper = importlib.util.module_from_spec(wrapper_spec)
    wrapper_spec.loader.exec_module(wrapper)

    def reference(value, positions):
        parts = []
        for axis, half in enumerate(value.chunk(2, dim=-1)):
            q = half.shape[-1] // 2
            freq = positions[..., axis].float()[..., None] / (
                100.0 ** (torch.arange(q, device=value.device).float() / q))
            cos = torch.cat([freq, freq], dim=-1).cos().to(value.dtype)[:, None]
            sin = torch.cat([freq, freq], dim=-1).sin().to(value.dtype)[:, None]
            left, right = half.chunk(2, dim=-1)
            parts.append(half * cos + torch.cat([-right, left], dim=-1) * sin)
        return torch.cat(parts, dim=-1)

    for index in range(torch.cuda.device_count()):
        device = torch.device("cuda", index)
        with torch.cuda.device(device):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                for dim in (64, 128):
                    stream = torch.cuda.Stream(device=device)
                    with torch.cuda.stream(stream):
                        positions = torch.randint(0, 128, (2, 37, 2), device=device)
                        # This is the strided B,H,N,D layout passed by MASt3R.
                        value = torch.randn(2, 37, 3, dim, device=device, dtype=dtype).transpose(1, 2)
                        expected = reference(value, positions)
                        grad = torch.randn_like(value)
                        leaf = value.detach().requires_grad_()
                        actual = wrapper.cuRoPE2D()(leaf * 1.0, positions)
                        actual.backward(grad)
                        inverse_positions = -positions
                        expected_grad = reference(grad, inverse_positions)
                    stream.synchronize()
                    tolerance = {torch.float32: 2e-4, torch.float16: 5e-3, torch.bfloat16: 4e-2}[dtype]
                    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
                    torch.testing.assert_close(leaf.grad, expected_grad, rtol=tolerance, atol=tolerance)
    # Verify that the model actually selects this extension, not the fallback.
    sys.path.insert(0, str(SOURCE.parents[1]))
    from models.pos_embed import RoPE2D
    if RoPE2D.__name__ != "cuRoPE2D":
        raise RuntimeError("MASt3R still selects the PyTorch RoPE2D fallback")
    print(json.dumps({"installation": "rope2d_check", "status": "complete",
                      "extension": str(extension), "devices": torch.cuda.device_count(),
                      "forward_backward": True, "nondefault_stream": True,
                      "dtypes": ["float32", "float16", "bfloat16"]}), flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    records = Path(args.records).expanduser().resolve()
    if records.is_relative_to(ROOT):
        parser.error("Build output must stay outside RealSG")
    if not 1 <= args.jobs <= 32:
        parser.error("--jobs must be between 1 and 32")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    build = records / "build/rope2d/lib"
    if args.check:
        validate(build)
        return
    for name in ("curope.cpp", "kernels.cu", "curope2d.py"):
        if not (SOURCE / name).is_file():
            raise RuntimeError("Missing pinned RoPE2D source: " + str(SOURCE / name))
    home = scoped_toolkit(toolkit(torch, args.offline), records)
    driver = records / "build/rope2d/driver"
    driver.mkdir(parents=True, exist_ok=True)
    build.mkdir(parents=True, exist_ok=True)
    kernel = (SOURCE / "kernels.cu").read_text()
    if 'AT_DISPATCH_FLOATING_TYPES_AND_HALF(tokens.type(),' not in kernel:
        raise RuntimeError("Unknown upstream RoPE2D kernel; review compatibility changes")
    kernel = kernel.replace("AT_DISPATCH_FLOATING_TYPES_AND_HALF(tokens.type(),",
                            "AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16, tokens.scalar_type(),")
    kernel = kernel.replace("#include <cuda_runtime.h>",
                            "#include <cuda_runtime.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAStream.h>")
    kernel = kernel.replace("    const int B = tokens.size(0); // batch size",
                            "    const c10::cuda::CUDAGuard device_guard(tokens.device());\n    const int B = tokens.size(0); // batch size")
    kernel = kernel.replace("<<<N_BLOCKS, THREADS_PER_BLOCK, SHARED_MEM>>>",
                            "<<<N_BLOCKS, THREADS_PER_BLOCK, SHARED_MEM, c10::cuda::getCurrentCUDAStream()>>>")
    # Keep shared-memory reads in one head separate from writes for the next.
    kernel = kernel.replace("    }\n}\n\nvoid rope_2d_cuda",
                            "        __syncthreads();\n    }\n}\n\nvoid rope_2d_cuda")
    kernel = kernel.replace("    }));\n}", "    }));\n    CHECK_KERNEL();\n}")
    write_if_changed(driver / "kernels.cu", kernel)
    write_if_changed(driver / "curope.cpp", (SOURCE / "curope.cpp").read_text())
    setup = """from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
setup(name="realsg-curope", ext_modules=[CUDAExtension(
    name="curope", sources=["curope.cpp", "kernels.cu"],
    extra_compile_args={"cxx": ["-O3", "-std=c++20"],
                        "nvcc": ["-O3", "-std=c++20", "--use_fast_math"]})],
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)})
"""
    write_if_changed(driver / "setup.py", setup)
    archs = sorted({f"{a}.{b}" for a, b in
                    (torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count()))})
    env = {**os.environ, "CUDA_HOME": str(home),
           "PATH": str(home / "bin") + os.pathsep + os.environ.get("PATH", ""),
           "TORCH_CUDA_ARCH_LIST": ";".join(archs), "MAX_JOBS": str(args.jobs),
           "PYTHONDONTWRITEBYTECODE": "1"}
    print(json.dumps({"installation": "rope2d", "status": "building",
                      "cuda_home": str(home), "architectures": archs}), flush=True)
    run([sys.executable, "-B", driver / "setup.py", "build_ext",
         "--build-lib", build, "--build-temp", records / "build/rope2d/objects"],
        cwd=driver, env=env)
    validate(build)
    # The SegMASt3R overlay processes main-environment .pth registrations.
    pth = Path(sysconfig.get_path("purelib")) / "realsg_curope.pth"
    pth.write_text(str(build) + "\n")
    print(json.dumps({"installation": "rope2d", "status": "complete",
                      "registration": str(pth)}), flush=True)

if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, AssertionError, subprocess.CalledProcessError) as error:
        print(json.dumps({"installation": "rope2d", "status": "incomplete",
                          "reason": str(error)}), flush=True)
        raise SystemExit(1)
