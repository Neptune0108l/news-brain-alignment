"""Render available numeric maps and ROI masks; original PowerPoint layouts are not reproduced."""
from pathlib import Path
from common import shared_args,output_path


def main():
    parser=shared_args(__doc__)
    parser.add_argument("--figure",choices=["3","5","S1"],required=True)
    args=parser.parse_args()
    import nibabel as nib
    import numpy as np
    from nilearn import plotting
    out=output_path(args.out)
    # Prefer the submitted files when the repository's flat data folder is used.
    submitted={
        "3":("Figure3_group_weight_fdr_mask_q05.nii.gz",None),
        "5":("Figure5_Qwen_raw_TH_minus_SH_mean_delta_RSA.nii.gz",
             "Figure5_Qwen_raw_TH_minus_SH_significant_FWER.nii.gz"),
        "S1":("Figure_S1DeepSeek_raw_TH_minus_SH_mean_delta_RSA.nii.gz",
              "Figure_S1DeepSeek_raw_TH_minus_SH_significant_FWER.nii.gz"),
    }
    effect,mask_name=submitted[args.figure]
    if (args.data/effect).is_file():
        path=args.data/effect
        mask_path=args.data/mask_name if mask_name else None
        if mask_path is not None and not mask_path.is_file():
            raise FileNotFoundError(mask_path)
        image=nib.load(path)
        if args.figure=="3":
            # Only a binary mask is supplied: do not present it as t statistics.
            values=image.get_fdata()
            if not np.isin(values,[0,1]).all():
                raise ValueError("Expected the submitted binary Figure 3 significance mask")
            display=plotting.plot_roi(image,display_mode="z",cut_coords=8,
                title="Decoding-weight significance mask; BH-FDR q < 0.05",
                colorbar=False,draw_cross=False)
        else:
            values=image.get_fdata()
            # NaNs outside the searchlight field are background, not effect values.
            clean=nib.Nifti1Image(np.where(np.isfinite(values),values,0),
                                image.affine,image.header.copy())
            name="Qwen2.5-7B" if args.figure=="5" else "DeepSeek-R1-8B"
            display=plotting.plot_stat_map(clean,display_mode="z",cut_coords=8,
                symmetric_cbar=True,threshold=None,title=name+" mean RSA difference TH-SH",
                colorbar=True,draw_cross=False)
            display.add_contours(nib.load(mask_path),levels=[.5],colors="black",linewidths=.6)
        display.savefig(out/f"figure_{args.figure}_brain_slices.png",dpi=180)
        display.close()
        return
    if args.figure=="3":
        path=args.data/"spatial/figure3/group_weight_t_map_fdr_q05.nii.gz"
        title="Group t of decoding weights; BH-FDR q < 0.05"
    elif args.figure=="5":
        path=args.data/"spatial/figure5/Qwen_raw_TH_minus_SH_mean_delta_RSA.nii.gz"
        title="Qwen2.5-7B mean RSA difference TH−SH"
    else:
        path=args.data/"spatial/figureS1/DeepSeek_raw_TH_minus_SH_mean_delta_RSA.nii.gz"
        title="DeepSeek-R1-8B mean RSA difference TH−SH"
    image=nib.load(path)
    display=plotting.plot_stat_map(image,display_mode="z",cut_coords=8,symmetric_cbar=True,
                                   threshold=None if args.figure!="3" else 1e-12,
                                   title=title,colorbar=True,draw_cross=False)
    if args.figure!="3":
        name=("Qwen_raw_TH_minus_SH_significant_FWER_raw_only.nii.gz" if args.figure=="5"
              else "DeepSeek_raw_TH_minus_SH_significant_FWER.nii.gz")
        display.add_contours(nib.load(path.parent/name),levels=[.5],colors="black",linewidths=.6)
    display.savefig(out/f"figure_{args.figure}_brain_slices.png",dpi=180)
    display.close()


if __name__=="__main__":
    main()
