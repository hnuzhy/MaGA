"""SemiUHPE's original Sim3DR visualization (renderer.py + vis_plot.py),
copied verbatim from the SemiUHPE repository (only the import path is set up
here).  The compiled Sim3DR_Cython extension lives in this folder's Sim3DR/
package (Windows build, see build_sim3dr.bat / setup.py).  This directory is
self-contained: nothing outside it is imported from SemiUHPE."""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from renderer import Renderer                       # noqa: E402  (SemiUHPE src/renderer.py)
from vis_plot import (                              # noqa: E402
    bbox_is_dict,
    convert_euler_bbox_to_6dof,
    convert_rotmat_bbox_to_6dof,
    get_bbox_intrinsics,
    pose_bbox_to_full_image,
)

__all__ = [
    "Renderer",
    "bbox_is_dict",
    "convert_euler_bbox_to_6dof",
    "convert_rotmat_bbox_to_6dof",
    "get_bbox_intrinsics",
    "pose_bbox_to_full_image",
]
