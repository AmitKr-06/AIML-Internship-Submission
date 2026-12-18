from setuptools import find_packages, setup

setup(
    name="src",
    packages=find_packages(),
    version="0.1.0",
    description=(
        "End-to-end vehicle damage assessment pipeline: vehicle and damage input gates, "
        "damage detection, severity and risk triage, illustrative repair-cost estimates "
        "and rule-based claim screening, with adjuster review."
    ),
    author="Amit Kumar",
    license="",
)