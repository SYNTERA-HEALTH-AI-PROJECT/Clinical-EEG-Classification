#!/usr/bin/env python3
"""Read-only structural, provenance, and numerical audit of supplied R09 results ZIP."""
import argparse,zipfile,io,json,re
from pathlib import Path
import pandas as pd
import numpy as np

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--zip',required=True);ap.add_argument('--output-root',required=True)
 a=ap.parse_args();out=Path(a.output_root)/'04_M9_CLOSEOUT'/'R09_AUDIT';out.mkdir(exist_ok=True,parents=True)
 with zipfile.ZipFile(a.zip) as z:
  csv=lambda name:pd.read_csv(io.BytesIO(z.read(name)))
  job=csv('01_JOBS/R09_ASSIGNMENTS.csv')
  per=csv('03_FINAL/per_job_metrics.csv')
  agg=csv('03_FINAL/P1_P2_P3_subject_aggregated_metrics.csv')
  p4=csv('03_FINAL/P4_transfer_gaps.csv')
  site=csv('03_FINAL/P3_site_probe_metrics.csv')
  pred=csv('03_FINAL/all_job_predictions.csv')
  status=json.loads(z.read('03_FINAL/R09_STATUS.json'))
  runs=[n for n in z.namelist() if re.match(r'^02_RUNS/(?:P1_WITHIN|P2_PAIRWISE|P3_SITE_PROBE)/job\d+/run_metrics\.json$',n)]
  runids={int(re.search(r'/job(\d+)/',n).group(1)) for n in runs}
  extrarun=runids-set(job.job_id.astype(int))
  missingrun=set(job.job_id.astype(int))-runids
  site_row=site.iloc[0] if not site.empty else None
  s=[]
  s.append('# R09 Results: scientific and provenance audit')
  s.append('')
  s.append('This report is generated directly from the supplied ZIP. It does not create or alter training results.')
  s.append('')
  s.append(f'- Final JSON status: **{status.get("status")}**, reported jobs: **{status.get("planned_jobs")}**.')
  s.append(f'- Archived original assignment CSV: **{len(job)}** jobs; run_metrics.json files: **{len(runs)}**; unique run IDs: **{len(runids)}**.')
  s.append(f'- Job IDs present in result folders but absent from archived assignment CSV: **{len(extrarun)}** (range {min(extrarun) if extrarun else "none"}–{max(extrarun) if extrarun else "none"}).')
  s.append(f'- Assignment IDs without run_metrics.json: **{len(missingrun)}**.')
  s.append('')
  s.append('## Within-cohort and cross-cohort results')
  for _,r in agg.iterrows():
   s.append(f'- {r.stage}: {r.sources} → {r.target}, {len(str(r.channels).split(","))} channels, N={int(r.n_unique_test_participants)}, jobs={int(r.n_jobs)}, BAcc={r.balanced_accuracy:.3f}, AUROC={r.auroc:.3f}.')
  s.append('')
  s.append('## Transfer gap on same target participants and channel set')
  for _,r in p4.iterrows():
   s.append(f'- {r.sources} → {r.target}: BAcc {r.within_bacc:.3f} within target vs {r.external_bacc:.3f} transfer; gap={r.transfer_gap_bacc:.3f} (reported CI {r.transfer_gap_bacc_ci_low:.3f}–{r.transfer_gap_bacc_ci_high:.3f}).')
  if site_row is not None:s.append(f'- Site probe on n={int(site_row["n"])} participants: accuracy={site_row.accuracy:.3f}; BAcc={site_row.balanced_accuracy:.3f}. Dataset identity is strongly predictable and potentially confounding.')
  s.append('')
  s.append('## Interpretation and limits')
  s+=['- Good within-cohort results do **not** establish transportability: transfer BAcc at chance in both Warsaw↔Moscow directions.',
      '- Two different Warsaw within-cohort runs exist: a 19-channel and a harmonized 16-channel version. Use the **16-channel** baseline for transfer-gap comparisons; do not double-count Warsaw as two independent cohorts.',
      '- Cross-cohort results are limited to 3 seeds per direction, not 150 repeated external evaluations. Baseline P1 uses 10×5×3 resampling; methods and training-data sizes differ.',
      '- ASEEG channel identities remain unnamed and cannot currently support validated ASEEG→Warsaw/Moscow transfer. No external dementia cohort is evaluated here.',
      '- The aggregated metrics are calculated after averaging 30 out-of-fold probabilities per participant (P1) and 3 predictions per participant (P2). They are not 30 independent observations per patient.',
      '- P3 pooled-model leave-one-cohort-out jobs are absent. P3 site probe exists but is not pooled classification.',
      '- Archived `01_JOBS/R09_ASSIGNMENTS.csv` and `01_JOBS/JOBS_STATUS.json` are stale relative to run folders; preserve run evidence and archive a newly reconciled inventory before submission.',
      '- The ZIP contains a preflight audit from before Moscow was added; provenance should be regenerated against the final code/registry and channel-order evidence checked.',
      '- Site probe is a cohort-identity classifier, not a clinical-diagnosis classifier; age, instrumentation, population and acquisition differences are all possible causes.',
      '- This dataset contains no evidence to attribute transfer failure to a single mechanism or to conclude a universal failure of the method.']
  s.append('')
  s.append('## Complete checklist before final manuscript')
  s.append('- Regenerate and freeze full job assignment and preflight manifest without changing completed checkpoints; document code/manifest hashes. Confirm no duplicated participants across independent cohorts.')
  s.append('- Report P3 pooled leave-one-cohort-out and dementia external transfer as unavailable/not tested unless the actual experiments and independent datasets are provided. Do not mark all of reviewer M6 complete.')
  s.append('- Verify physical electrode order and source units from Moscow documentation before reporting a spatially harmonized transfer conclusion; runtime `channel_verified=True` alone is insufficient evidence.')
  (out/'R09_SCIENTIFIC_AUDIT.md').write_text('\n'.join(s)+'\n',encoding='utf-8')
  # The inventory is reconstructed FROM results, not the original registered assignment plan.
  inventory=per[['job_id','stage','family','sources','target','channels','seed','repeat','fold']].copy()
  inventory['inventory_origin']='reconstructed_from_finished_run_metrics_NOT_original_assignment'
  # Add site probe metadata (no class label/train source invented).
  inventory=pd.concat([inventory,pd.DataFrame([{'job_id':int(site_row.job_id),'stage':'P3_SITE_PROBE','family':site_row.family,'sources':None,'target':None,'channels':None,'seed':None,'repeat':None,'fold':None,'inventory_origin':'reconstructed_from_site_probe_metrics_NOT_original_assignment'}])],ignore_index=True)
  inventory.sort_values('job_id').to_csv(out/'R09_COMPLETED_JOB_INVENTORY_RECONSTRUCTED.csv',index=False)
  print('\n'.join(s[:30]));print('Saved',out)

if __name__=='__main__':main()
