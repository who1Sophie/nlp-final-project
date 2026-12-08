"""Print the environment used for a run, so the README can record exact versions.

  python print_versions.py
"""
import platform
from importlib.metadata import version, PackageNotFoundError

PACKAGES = ["pandas", "numpy", "scipy", "scikit-learn", "nltk", "sentence-transformers", "torch"]

print("python", platform.python_version())
for name in PACKAGES:
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "not installed")

try:
    from embed_classifier import EMBED_MODEL
    print("embedding model", EMBED_MODEL)
except Exception as err:          # the model name is optional information
    print("embedding model: could not read from embed_classifier.py:", err)
