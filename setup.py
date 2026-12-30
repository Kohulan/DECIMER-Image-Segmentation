#!/usr/bin/env python

import setuptools

# Keras 2 (TensorFlow 2.12 to 2.15) and Keras 3 (2.16 and newer) are both supported. The upper
# limit is the newest TensorFlow that the tests have passed on; raise it after they pass on a newer
# one.
TENSORFLOW = "tensorflow>=2.12.0,<2.23"
REPOSITORY = "Kohulan/DECIMER-Image-Segmentation"

with open("README.md", "r") as fh:
    long_description = fh.read()

# The README's pictures have paths relative to the repository, which GitHub shows but PyPI cannot
# find: point them to the files on GitHub.
long_description = long_description.replace(
    'src="assets/', f'src="https://raw.githubusercontent.com/{REPOSITORY}/master/assets/'
)

setuptools.setup(
    name="decimer_segmentation",
    version="1.7.3",
    author="Kohulan Rajan",
    author_email="kohulan.rajan@uni-jena.de",
    maintainer="Kohulan Rajan",
    maintainer_email="kohulan.rajan@uni-jena.de",
    description="DECIMER Segmentation - Extraction of chemical structure depictions from scientific literature",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url=f"https://github.com/{REPOSITORY}",
    packages=setuptools.find_packages(exclude=["tests", "tests.*"]),
    license="MIT",
    install_requires=[
        TENSORFLOW,
        # NumPy 2.6.0 breaks `import tensorflow` (TensorFlow 2.20 to 2.22.1). Raise the cap when a
        # TensorFlow that imports with NumPy 2.6 is out.
        "numpy>=1.22,<2.6",
        "scikit-image>=0.2.0",
        "pillow",
        "opencv-python",
        "matplotlib",
        "scipy",
        "pystow>=0.5",  # download() with progress_bar and tqdm_kwargs
        # Reads PDF files (Apache-2.0 / BSD-3-Clause); 4.30 to 5.x are tested.
        "pypdfium2>=4.30.0,<6",
    ],
    extras_require={
        # PyMuPDF, an alternative PDF reader (pdf_backend="pymupdf"). It is licensed
        # under the AGPL-3.0, so it is not installed unless asked for:
        # pip install "decimer-segmentation[pdf]"
        "pdf": ["PyMuPDF"],
    },
    package_data={"decimer_segmentation": ["mrcnn/*.*"]},
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Programming Language :: Python :: 3.13",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: 3 :: Only",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
    ],
    python_requires=">=3.10",
)
