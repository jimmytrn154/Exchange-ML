"""Extract bone crops for Fig. 1 from paired PENGWIN image and label volumes."""
import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk


PART = "PENGWIN26_task1_2_train_part1"
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "dataset" / "PENGWIN26_task1_2" / PART


def extract(case_dir, base, output_dir):
    image, label = (sitk.ReadImage(str(case_dir / name)) for name in ("image.mha", "label.mha"))
    if (image.GetDimension() != 3 or image.GetSize() != label.GetSize()
            or not np.allclose(image.GetSpacing(), label.GetSpacing(), rtol=0, atol=1e-6)
            or not np.allclose(image.GetOrigin(), label.GetOrigin(), rtol=0, atol=1e-6)
            or not np.allclose(image.GetDirection(), label.GetDirection(), rtol=0, atol=1e-6)):
        raise ValueError(f"{case_dir}: expected matching 3D image and label geometry")

    img = sitk.GetArrayViewFromImage(image)
    lab = sitk.GetArrayViewFromImage(label)
    bone = (lab >= base) & (lab < base + 50)
    if not bone.any():
        raise ValueError(f"{case_dir}: no labels in range {base}–{base + 49}")

    # SimpleITK arrays are indexed in ZYX order. Preserve the original 20-voxel margin.
    crop = tuple(slice(max(axis.min() - 20, 0), axis.max() + 21) for axis in np.where(bone))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{case_dir.name}_{base}.npz"
    np.savez_compressed(
        path,
        img=img[crop].astype(np.int16),
        lab=np.where(bone[crop], lab[crop], 0).astype(np.int16),
        spacing=image.GetSpacing(),
        direction=image.GetDirection(),
    )
    print(path, img[crop].shape, image.GetSpacing())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Directory containing the case folders, e.g. 039/")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("cases", nargs="+", metavar="CASE:BASE", help="Use 039:1 for Fig. 1")
    args = parser.parse_args()
    for spec in args.cases:
        case, base = spec.split(":")
        extract(args.root / case, int(base), args.output_dir)


if __name__ == "__main__":
    main()
