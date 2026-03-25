#!/usr/bin/env python
# encoding: utf-8
from setuptools import setup, find_packages

setup(
    name='pass_marl',
    version='0.1.0',
    description='PASS: Physically Asynchronous, Semantically Synchronized Multi-Agent RL Framework',
    packages=find_packages(),
    classifiers=[
        'Programming Language :: Python :: 3',
        'Operating System :: OS Independent',
    ],
    python_requires='>=3.9',
    install_requires=[
        'torch',
        'numpy',
        'gym==0.22.0',
        'wandb',
        'tqdm',
        'pyyaml',
        'munch',
        'matplotlib',
        'seaborn',
        'pygame',
        'openai',
    ],
)
