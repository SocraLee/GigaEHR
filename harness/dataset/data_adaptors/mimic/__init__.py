"""Builders of the MIMIC-IV datasets.

Shared modules
  knowledge           event families, look-back windows, category vocabularies
  meds_events         MIMIC-IV 3.1 MEDS events -> dataset files
  csv_cohorts         cohorts read from the MIMIC-IV CSVs (AMI diagnosis, heparin, vancomycin), subject-level split,
                      label ICD codes to remove from the inputs

Task builders
  csv_cohort_dataset  heparin titration, vancomycin dosing, and the source AMI diagnosis cohort
  diagnosis           diagnosis tasks with cohort and events from MEDS (pancreatitis, DKA, rhabdomyolysis,
                      hyperparathyroidism, acetaminophen toxicity, DIC, SBP)
  diagnosis_firewall  removes events of the index admission's own care; applied to every diagnosis dataset
  diagnosis_realign   AMI diagnosis dataset without planned admissions, with diagnosis_firewall applied
  prognosis           one-year new-diagnosis tasks in the style of EHRSHOT (AMI, hyperlipidaemia, pancreatic cancer)
"""
