"""Helpers shared by the bringup launch files."""
from __future__ import annotations

import os

import launch.logging
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def include_optional(package: str, launch_file: str, arguments: dict | None = None) -> list:
    """Include <package>/launch/<launch_file> if it is installed, otherwise warn and return nothing.

    The path is resolved when the launch runs (not at import time), so the stack still starts with
    whatever subset of packages is built - useful while the pieces are developed separately. A
    missing piece is loud (a warning naming it), never silent.
    """
    log = launch.logging.get_logger("qnav_bringup")
    try:
        path = os.path.join(get_package_share_directory(package), "launch", launch_file)
    except PackageNotFoundError:
        log.warning(f"package '{package}' is not installed: skipping {launch_file}")
        return []
    if not os.path.isfile(path):
        log.warning(f"{path} does not exist: skipping {launch_file}")
        return []
    args = {k: str(v) for k, v in (arguments or {}).items()}
    return [IncludeLaunchDescription(PythonLaunchDescriptionSource(path), launch_arguments=args.items())]


def truthy(text: str) -> bool:
    return text.strip().lower() in ("1", "true", "yes", "on")
