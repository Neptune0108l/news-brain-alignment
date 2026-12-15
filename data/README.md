# Submitted Source Data

This directory contains six final figure workbooks and five NIfTI spatial maps. The 11 supplied files are preserved byte for byte from the final submission data folder.

| File | Content |
|---|---|
| `Figure_1_Source_Data.xlsx` | MIND user-level ranking metrics, group summaries, and paired comparisons |
| `Figure_2_Source_Data.xlsx` | W2R participant-level prediction metrics, group summaries, and paired comparisons |
| `Figure_3_Source_Data.xlsx` | Participant decoding correlations, ROI activity-rating correlations, and ROI group statistics |
| `Figure_4_Source_Data.xlsx` | Brain-behavior and model-related RSA, adopted comparisons, and neural-reference summaries |
| `Figure_5_Source_Data.xlsx` | Qwen layer-wise RSA, summaries, repeated-measures ANOVA, and final-layer comparisons |
| `Figure_S1_Source_Data.xlsx` | DeepSeek layer-wise RSA, summaries, ANOVA, and final-layer comparisons |
| `Figure3_group_weight_fdr_mask_q05.nii.gz` | Binary significance mask for group decoding weights at BH-FDR q < 0.05 |
| `Figure5_Qwen_raw_TH_minus_SH_mean_delta_RSA.nii.gz` | Qwen unthresholded mean TH minus SH searchlight RSA difference |
| `Figure5_Qwen_raw_TH_minus_SH_significant_FWER.nii.gz` | Qwen searchlight FWER significance mask |
| `Figure_S1DeepSeek_raw_TH_minus_SH_mean_delta_RSA.nii.gz` | DeepSeek unthresholded mean TH minus SH searchlight RSA difference |
| `Figure_S1DeepSeek_raw_TH_minus_SH_significant_FWER.nii.gz` | DeepSeek searchlight FWER significance mask |

AO provides historical article text without response labels. TH includes true article-response pairings. SH permutes responses across the same historical articles.

Correlations and ranking metrics are dimensionless; MAE is measured in rating points. Consult worksheet column names for the exact saved statistics and correction families. Input workbooks are not rewritten by the analysis command.

These are supporting results, not a complete raw-data archive. Trial-level model predictions, beta matrices, raw images, model weights, and full hidden-state tensors are not present.
