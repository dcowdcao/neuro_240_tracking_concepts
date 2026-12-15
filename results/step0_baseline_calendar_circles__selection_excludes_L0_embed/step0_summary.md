# Step 0 summary: gpt2

## months: **PRESENT**
- sites passing C1+C2+C3 on development templates: ['L1', 'L2', 'L3', 'L4', 'L5', 'L6', 'L7', 'L8', 'L9', 'L10', 'L11']
- selected analysis site: L2
- confirmation templates at selected site: C1 rho=0.633 (p=9.999e-05), C2 diff=0.117 CI [0.094, 0.123], C3 err=8.0 deg (p=0.000999) -> passes_all=True
- baseline successor accuracy (argmax among months tokens): 0.04 (n=24; mean prob on months tokens 0.00)
- baseline predecessor accuracy (argmax among months tokens): 0.08 (n=24; mean prob on months tokens 0.00)

## days_of_week: **PRESENT**
- sites passing C1+C2+C3 on development templates: ['L2', 'L3', 'L4', 'L5', 'L6', 'L7']
- selected analysis site: L6
- confirmation templates at selected site: C1 rho=0.819 (p=0.002778), C2 diff=0.071 CI [0.045, 0.101], C3 err=5.4 deg (p=0.004) -> passes_all=True
- baseline successor accuracy (argmax among days_of_week tokens): 0.29 (n=14; mean prob on days_of_week tokens 0.03)
- baseline predecessor accuracy (argmax among days_of_week tokens): 0.14 (n=14; mean prob on days_of_week tokens 0.03)

**Decision (pre-registered rule A.5):** Months PRESENT: gate concept = months on this model.

Runtime: 176 s on cpu. Code: commit f5e51cd82c8a3c56a64ac80be0a3b96c486152fb (dirty tree: False).
