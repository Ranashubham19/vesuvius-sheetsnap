"""SheetSnap: CT-guided global non-crossing surface snapping and inpainting for Vesuvius tifxyz meshes."""

from .tifxyz_io import TifxyzMesh, read_tifxyz, write_tifxyz, export_obj, fetch_s3_tifxyz
from .omezarr import OmeZarrVolume
from .ct_profile import SheetProfileConfig, compute_normals, extract_ct_profiles, compute_sheet_response
from .solver import SnapConfig, SnapResult, snap_surface_global
from .repair import RepairConfig, RepairResult, inpaint_holes_ct_guided, detect_and_fix_sheet_switches
from .render import (
    render_surface_volume,
    compute_fiber_metrics,
    compute_surface_ct_alignment,
    extract_xy_cross_section,
)

__all__ = [
    "TifxyzMesh",
    "read_tifxyz",
    "write_tifxyz",
    "export_obj",
    "fetch_s3_tifxyz",
    "OmeZarrVolume",
    "SheetProfileConfig",
    "compute_normals",
    "extract_ct_profiles",
    "compute_sheet_response",
    "SnapConfig",
    "SnapResult",
    "snap_surface_global",
    "RepairConfig",
    "RepairResult",
    "inpaint_holes_ct_guided",
    "detect_and_fix_sheet_switches",
    "render_surface_volume",
    "compute_fiber_metrics",
    "compute_surface_ct_alignment",
    "extract_xy_cross_section",
]
__version__ = "0.1.0"
