from setuptools import setup, find_packages
setup(
    name="sec-edgar-nlp",
    version="0.1.0",
    description="NLP signals from SEC 10-K MD&A sections using Loughran-McDonald dictionaries",
    package_dir={"": "src"},
    packages=find_packages(where="src"),
    python_requires=">=3.10",
)
