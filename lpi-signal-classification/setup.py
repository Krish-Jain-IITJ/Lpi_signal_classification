from setuptools import setup, find_packages
setup(
    name="lpi-signal-classification",
    version="1.0.0",
    description="DRDO DIA-CoE LPI Signal Classification & FH Hop Rate Estimation",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=open("requirements.txt").read().splitlines(),
)
