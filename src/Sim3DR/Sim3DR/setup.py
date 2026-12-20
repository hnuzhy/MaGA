"""Build the original Sim3DR Cython extension on Windows (MSVC).

Only the build script differs from SemiUHPE/Sim3DR/setup.py:
  * distutils -> setuptools (Python 3.13 removed distutils),
  * the GCC flag "-std=c++11" -> MSVC "/std:c++14",
  * cythonize(..., language_level=3).
The Cython code (lib/rasterize.pyx) and the C++ kernel (lib/rasterize_kernel.cpp)
are byte-for-byte the SemiUHPE originals.
"""

from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

ext = Extension(
    "Sim3DR_Cython",
    sources=["lib/rasterize.pyx", "lib/rasterize_kernel.cpp"],
    language="c++",
    include_dirs=[numpy.get_include()],
    extra_compile_args=["/std:c++14", "/O2"],
)

setup(
    name="Sim3DR_Cython",
    ext_modules=cythonize([ext], language_level=3, quiet=True),
)
