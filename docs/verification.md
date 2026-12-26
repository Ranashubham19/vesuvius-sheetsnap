# Validation record

The sub-grid spacing is in voxels of the selected level-0 scan. Published surface coordinates are proxy references. A measured error to those coordinates is distinct from error to the physical sheet.

## What is checked

* The package tests include degenerate distance and straightness residuals, directional derivatives, held-out coordinate independence, a sparse plane crossing, malformed masks, a two-page mask round trip and source-isolated chunk reads.
* The audit regenerates the README results region and the proposed issue text in memory, compares them character-for-character with the files and verifies the seven PNG checksums. It checks the local issue text. It does not fetch or modify GitHub comments.
* The live audit runs three CLI workflows. Its switch fixture adds 9 voxels along the estimated normals of a 4 × 4 island. The test measures reconstruction error and changes outside the synthetic island. Dilation can move additional known cells.
* The replay checker uses relative tolerance 1e-5 or absolute tolerance 1e-4 on floats. It checks the convergence flag but permits finite differences in iteration count, termination code and optimality. The snapshot identifies the source meshes by SHA-256. CT and m7 come from the versioned paths in [inputs.json](inputs.json).
* Native integration checks use Villa commit 54e1f07ad8097953035351f4b1db834ee1d59c99. They cover the metadata parser, point collections and inpaint routine. TIFF pixels are tested with Python fixtures. The full Villa application and interactive mask editor have not been tested.
* The Linux whole-grid run uses a 2-core quota and an 8 GiB memory limit. The process peak comes from getrusage. Reported wall time includes both detectors and output verification. Host speed and cache state affect timing.

## Boundaries of the evidence

The nearby PHercParis4 crops were chosen around the reported gap. They overlap in context and do not constitute independent scrolls. There are no expert winding labels or independent labels for the two real gaps. The Experiments 1 and 5 results share a single crop. CT and m7 are inputs in some comparisons. Scoring against them measures alignment. The known-coordinate checks for the repair cases cover only the requested test regions. No complete CT-guided traversal of the 22-million-cell mesh has been measured.
