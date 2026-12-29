"""System 2: an LLM reads one patient's full record, alone or guided by the delivered System 1 program.

record    patient record as text
calls     LLM calls with token counts per case and retries
sample    which sealed cases a run reads
program   delivered System 1 program of a run directory (skill text, path of a patient)
system1   System 1 probability (confidence head, Platt recalibration on validation) and its per-input terms
alone     System 2 alone (CLI)
guided    guided System 2 (CLI)
"""
