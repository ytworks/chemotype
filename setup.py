"""Builds the optional native CPU kernel. All project metadata lives in pyproject.toml."""

from setuptools import Extension, setup

setup(
    ext_modules=[
        Extension(
            "chemotype._ckernel",
            sources=["src/chemotype/_ckernel.c"],
            extra_compile_args=["-O3", "-fno-math-errno"],
            # Without a C compiler the install still succeeds and scaf uses the NumPy kernel.
            optional=True,
        )
    ]
)
