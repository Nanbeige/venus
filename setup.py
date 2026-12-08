import platform
import sys

from setuptools import find_packages, setup
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


def _fetch_requirements(path):
    with open(path) as fd:
        return [r.strip() for r in fd.readlines() if r.strip() and not r.startswith("#")]


# Custom wheel class to modify the wheel name
class bdist_wheel(_bdist_wheel):
    def finalize_options(self):
        _bdist_wheel.finalize_options(self)
        self.root_is_pure = False

    def get_tag(self):
        python_version = f"cp{sys.version_info.major}{sys.version_info.minor}"
        abi_tag = f"{python_version}"

        if platform.system() == "Linux":
            platform_tag = "manylinux1_x86_64"
        else:
            platform_tag = platform.system().lower()

        return python_version, abi_tag, platform_tag


setup(
    author="NBG Team (built on THUDM/slime)",
    name="slime",
    version="0.4.0+venus",
    description="Venus post-training extension stack built on THUDM/slime",
    packages=find_packages(include=["slime*", "slime_plugins*", "venus*"]),
    include_package_data=True,
    install_requires=_fetch_requirements("requirements.txt"),
    extras_require={
        "observability-deps": [
            "duckdb>=1.2.0",
            "pyarrow>=14.0.0",
            "fastapi>=0.110.0",
            "uvicorn>=0.27.0",
            "pydantic>=2.6.0",
        ],
        "qat": ["nvidia-modelopt"],
        "dev": ["pytest>=8.0.0", "pytest-asyncio>=0.23.0", "ruff>=0.6.0"],
    },
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Environment :: GPU :: NVIDIA CUDA",
        "License :: OSI Approved :: Apache Software License",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: System :: Distributed Computing",
    ],
    cmdclass={"bdist_wheel": bdist_wheel},
)
