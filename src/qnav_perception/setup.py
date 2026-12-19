import os
from glob import glob

from setuptools import setup

PACKAGE = "qnav_perception"
DATA_DIRS = ["config", "launch", "models"]


def tree(directory):
    """(install dir, files) pairs for every folder below directory, so share/ mirrors the source tree."""
    out = []
    for root, _, files in os.walk(directory):
        if files:
            out.append((os.path.join("share", PACKAGE, root), [os.path.join(root, f) for f in files]))
    return out


data = [("share/ament_index/resource_index/packages", ["resource/" + PACKAGE]), ("share/" + PACKAGE, ["package.xml"])]
for d in DATA_DIRS:
    if os.path.isdir(d):
        data += tree(d)

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=data,
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Rafael Soto Padilla",
    maintainer_email="rafasotop15@gmail.com",
    description=open("package.xml").read().split("<description>")[1].split("</description>")[0],
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": ["cloud_self_filter = qnav_perception.cloud_self_filter:main", "aruco_detector = qnav_perception.aruco_detector:main",
                                      "person_detector = qnav_perception.person_detector:main"]},
)
