from setuptools import find_packages, setup

setup(
    name="src",
    packages=find_packages(),
    version="0.1.0",
    description=("ChurnShield: telecom retention decisioning. Churn prediction, uplift modelling, "
        "budget-constrained offer optimization, A/B experiment analysis and a PostgreSQL store."
    ),
    author="Amit Kumar",
    python_requires=">=3.10",
    license="MIT",
)