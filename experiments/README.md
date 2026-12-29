# Experiments

Code and scores for the experiments behind the final system, including the ones that did not help. The cleaned-up final pipeline is in [`../src`](../src).

Scores are macro F0.5 on the frozen holdoutB unless the table says otherwise. "Oracle" is the score of a perfect matcher limited to the blocking candidates. All numbers come from the CSV files and logs of the runs.

| Folder | What was tried | Result |
| --- | --- | --- |
| **Blocking** |  |  |
| [`b001_native_script`](b001_native_script) | Character TF-IDF blocking, adding streams for native-script (Indic) names | see its CSVs |
| [`b002_combined`](b002_combined) | Combining name, address and native-script streams | see its CSV |
| [`b003_reverse_all`](b003_reverse_all) | Reverse search: every S2/S3 record looks for its best S1 | used by b004 |
| [`b004_reranker`](b004_reranker) | LightGBM re-ranker over the blocking pool | oracle 0.9929 at ~6.8 candidates |
| [`b005_dense`](b005_dense) | Fine-tuned multilingual-e5 retriever (**used in the final system**) | oracle 0.9988 at top 10, up to 0.9993 at top 20 |
| [`b006_france`](b006_france) | Label-free checks on the unseen country, France | diagnostic |
| [`b007_address`](b007_address) | Address normalisation views and a house-number stream | oracle 0.9916 at best of the listed settings |
| [`b008_ann`](b008_ann) | Approximate FAISS search against exact search (**IVF used in the final system**) | see its CSVs |
| **Matching** |  |  |
| [`m001_pipeline`](m001_pipeline) | LightGBM matcher with one-owner decoding (kept as the prefilter) | 0.97152 |
| [`m002_mdeberta`](m002_mdeberta) | mDeBERTa cross-encoder with fusion | 0.98568 |
| [`m003_fusion2`](m003_fusion2) | Fusion v2: missing-value flags, name rarity, look-alike features | 0.98673 |
| [`m003_k8`](m003_k8) | Cross-encoder trained on more candidates: top 5 / 6 / 7 | 0.98556 / 0.98687 / 0.98774 |
| [`m004_missing_tag`](m004_missing_tag) | `[MISSING]` tag for empty addresses | 0.98686 |
| [`m005_feature_suite`](m005_feature_suite) | House-number, street, IDF and competition features | 0.98742 |
| [`m006_combined`](m006_combined) | m004 cross-encoder with m005 features | 0.98761 |
| [`m007_siblings`](m007_siblings) | Evidence from the other records of the same entity (**no gain**) | 0.98759 |
| [`m008_whats_left`](m008_whats_left) | Wider shortlist, name-only cross-encoder; also M009, the new house-number parser | 0.98925 |
| [`m010_mmbert`](m010_mmbert) | mmBERT in place of mDeBERTa as cross-encoder | 0.98962 |
| [`m010_submit`](m010_submit) | Test prediction for M009 | 0.98925 |
| [`m011_ensemble`](m011_ensemble) | M009 with the top-7 cross-encoder added | 0.98950 |
| [`m012_tiebreak`](m012_tiebreak) | Tie-breaker for contested records (**no gain**) | 0.98944 |
| [`m013_big_ce`](m013_big_ce) | Street-aware mDeBERTa on a larger clean set | 0.98966 |
| [`m014_bge`](m014_bge) | bge-reranker-v2-m3 added to m013 | 0.98995 |
| [`m015_submit`](m015_submit) | Test prediction for m013 | 0.98966 |
| [`m016_mm_ens`](m016_mm_ens) | m015 with the first mmBERT added | no score saved |
| [`m017_pcheck`](m017_pcheck) | Is the prefilter probability hurting the fusion? (**no real difference**) | 0.98966 to 0.98969 |
| [`m018_bge_more`](m018_bge_more) | bge-reranker on the larger clean set | 0.99046 |
| [`m019_mmbert_more`](m019_mmbert_more) | mmBERT on the 2.9M-pair clean set (run scripts only) | scored in m020 |
| [`m020_mm_more_ens`](m020_mm_more_ens) | m015 + mmBERT-more / the same + bge-more (**best score**) | 0.99070 / **0.99087** |
| [`m021_final`](m021_final) | Final system: m015 + mmBERT-more, without bge (**submitted**) | 0.99070 |

Also here: `common/` (shared helpers), `splits/` (the frozen split), `analysis/` (one-off checks), `share/` (first blocker) and `package/` (scripts that assembled the submission).

## Using this code

- The scripts are kept as they were run. The original home folder is replaced by `/path/to`, so set that path before running.
- Many scripts read files written by earlier experiments, so they do not run on their own. For a pipeline that runs from start to end, use `run_training.sh` and `run_inference.sh` in the main folder.
- Not included: the challenge data, intermediate files, model weights, logs, and notebook outputs. Some logs and outputs contain challenge records, which may not be redistributed.
- Weights of the final models are on [Hugging Face](https://huggingface.co/jazl26/business-entity-resolution-models). Weights of the other experiments are not published.
