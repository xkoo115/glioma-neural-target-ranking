"""Register two published templates; no tumour or treatment outcomes enter this transform."""

import json
from pathlib import Path
import numpy as np
import nibabel as nib
import SimpleITK as sitk
from paths import DATA as S, WORK


def scalar(path):
    im = sitk.ReadImage(str(path))
    if im.GetDimension() == 4:
        im = im[:, :, :, 0]
    return sitk.Cast(im, sitk.sitkFloat32)


def affine_matrix(t):
    origin = np.array(t.TransformPoint((0.0, 0.0, 0.0)))
    linear = np.stack([np.array(t.TransformPoint(tuple(v))) - origin for v in np.eye(3)], axis=1)
    out = np.eye(4)
    out[:3, :3] = linear
    out[:3, 3] = origin
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ out @ flip


def fit(fixed, moving, start, affine=False):
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(40)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(0.25, 11041)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        1.3, 0.002, 200, relaxationFactor=0.6, gradientMagnitudeTolerance=1.0e-7
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2, 1])
    reg.SetSmoothingSigmasPerLevel([2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(start, inPlace=True)
    reg.Execute(fixed, moving)
    return start


def main():
    (WORK / "human").mkdir(parents=True, exist_ok=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    fixed = scalar(S / "spgr.nii")
    mni = scalar(S / "MNI-T1.nii.gz")
    mask = scalar(S / "MNI-brain.nii.gz")
    moving = mni * mask
    rigid = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.MOMENTS
    )
    rigid = fit(fixed, moving, rigid)
    aff = sitk.AffineTransform(3)
    aff.SetMatrix(rigid.GetMatrix())
    aff.SetCenter(rigid.GetCenter())
    aff.SetTranslation(rigid.GetTranslation())
    aff = fit(fixed, moving, aff, True)
    output = {}
    for name, t in [("rigid", rigid), ("affine", aff)]:
        warped = sitk.Resample(moving, fixed, t, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        brain = sitk.Resample(mask, fixed, t, sitk.sitkNearestNeighbor, 0.0, sitk.sitkFloat32)
        x = sitk.GetArrayFromImage(fixed)
        y = sitk.GetArrayFromImage(warped)
        a = x > 0
        b = sitk.GetArrayFromImage(brain) > 0.5
        use = a & b
        output[name] = {
            "sri_RAS_to_mni_RAS": affine_matrix(t).tolist(),
            "brain_dice": 2 * np.count_nonzero(use) / (a.sum() + b.sum()),
            "within_brain_correlation": float(np.corrcoef(x[use][::3], y[use][::3])[0, 1]),
        }
        sitk.WriteImage(warped, str(WORK / "human" / ("mni-in-sri-" + name + ".nii.gz")))
    (WORK / "human/sri-to-mni.json").write_text(json.dumps(output, indent=2) + "\n")
    print([(k, v["brain_dice"], v["within_brain_correlation"]) for k, v in output.items()])


if __name__ == "__main__":
    main()
