from setuptools import setup, find_packages

setup(
    name="sleep-analysis",
    version="0.1.0",
    description="Sleep data analysis and visualization",
    python_requires=">=3.8",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "scipy",
    ],
)
