# Castorice Chibi 3D Printable Figure (遐蝶 Q版坐姿手办模型)

Procedural Blender 4.5 modeling pipeline for a **one-piece watertight FDM 3D-printable figurine** (~110 mm tall) inspired by the Luckin Coffee collaboration chibi Castorice (遐蝶) illustrations, including:
- Seated Castorice in beige trench coat, braided sky-blue flower headband, twin bow-tied pigtails, crossbody gem bag, and L-finger chin pose
- Seated purple unicorn companion creature hugging a deer-logo coffee cup
- Unified scalloped cloud display pedestal with flat `Z = 0` bottom

## Directory Structure
- `scripts/` — Modular Blender Python (`bpy` / `bmesh` / `numpy`) modeling & inspection scripts
- `outputs/` — Generated `.blend` scene, print-ready watertight `.stl`, and multi-angle preview renders

## Build Command
```powershell
& "E:\liu\blender\blender.exe" -b -P scripts\build_castorice.py
```

## Print Specifications
- **Target Process**: FDM (PLA / PETG, 0.4 mm nozzle)
- **Target Height**: ~110 mm (1 BU = 1 mm)
- **Mesh State**: Single watertight manifold solid shell (`Z >= 0`)
