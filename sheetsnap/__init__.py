"""SheetSnap: CT-guided surface refinement and inpainting for Vesuvius tifxyz meshes."""

from .tifxyz_io import TifxyzMesh, read_tifxyz, write_tifxyz, export_obj, export_vc3d_points_json, fetch_s3_tifxyz
from .omezarr import OmeZarrVolume
from .ct_profile import SheetProfileConfig, compute_normals, extract_ct_profiles, compute_sheet_response
from .solver import SnapConfig, SnapResult, snap_surface_global
from .repair import RepairConfig, RepairResult, inpaint_holes_ct_guided, detect_and_fix_sheet_switches, detect_sheet_switch_suspects
from .tiled import TileConfig, snap_surface_tiled, inpaint_holes_tiled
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
    "export_vc3d_points_json",
    "fetch_s3_tifxyz",
    "OmeZarrVolume",
    "SheetProfileConfig",
    "compute_normals",
    "extract_ct_profiles",
    "compute_sheet_response",
    "SnapConfig",
    "SnapResult",
    "snap_surface_global",
    "TileConfig",
    "snap_surface_tiled",
    "inpaint_holes_tiled",
    "RepairConfig",
    "RepairResult",
    "inpaint_holes_ct_guided",
    "detect_and_fix_sheet_switches",
    "detect_sheet_switch_suspects",
    "render_surface_volume",
    "compute_fiber_metrics",
    "compute_surface_ct_alignment",
    "extract_xy_cross_section",
]
__version__ = "0.5.0"
