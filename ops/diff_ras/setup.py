from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch


def get_host_gpu_sm():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available on this system. Please ensure you have a compatible GPU and CUDA installed.")

    device_count = torch.cuda.device_count()
    if device_count == 0:
        raise RuntimeError("No CUDA-enabled GPU detected.")

    max_major = -1
    max_minor = -1

    for device_id in range(device_count):
        device_props = torch.cuda.get_device_properties(device_id)
        major = device_props.major
        minor = device_props.minor

        if (major > max_major) or (major == max_major and minor > max_minor):
            max_major = major
            max_minor = minor

    compute_cap = f'sm_{max_major}{max_minor}'
    return compute_cap


host_sm = get_host_gpu_sm()
additional_sms = ['sm_80', 'sm_89']

gencode_args = []

if host_sm not in additional_sms:
    additional_sms.append(host_sm)

for sm in additional_sms:
    gencode_args.extend([
        '-gencode', f'arch=compute_{sm.split("_")[1]},code={sm}'
    ])

host_compile_args = [
    '-Xcompiler', '-Wall',
    '-Xcompiler', '-Wextra',
    '-Xcompiler', '-Wno-sign-compare',
    '-Xcompiler', '-g0'
]

setup(
    name='rasterizer',
    ext_modules=[
        CUDAExtension(
            name='native_rasterizer',
            sources=[
                'src/rasterize_cuda.cpp',
                'src/rasterize_cuda_kernel.cu'
            ],
            extra_compile_args={
                'cxx': ['-O3', '-g0'],
                'nvcc': [
                    '-O3',
                    '--use_fast_math',
                    *gencode_args,
                    *host_compile_args
                ]
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
