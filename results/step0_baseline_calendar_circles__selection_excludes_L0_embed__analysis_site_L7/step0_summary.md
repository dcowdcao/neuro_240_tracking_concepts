# Step 0 summary: gpt2

## months: **PRESENT**
- sites passing C1+C2+C3 on development templates: ['L7']
- selected analysis site: L7
- confirmation templates at selected site: C1 rho=0.733 (p=9.999e-05), C2 diff=0.020 CI [0.003, 0.056], C3 err=8.0 deg (p=0.000999) -> passes_all=True
- baseline successor accuracy (argmax among months tokens): 0.04 (n=24; mean prob on months tokens 0.00)
- baseline predecessor accuracy (argmax among months tokens): 0.08 (n=24; mean prob on months tokens 0.00)

## days_of_week: **PRESENT**
- sites passing C1+C2+C3 on development templates: ['L7']
- selected analysis site: L7
- confirmation templates at selected site: C1 rho=0.771 (p=0.002778), C2 diff=0.035 CI [0.021, 0.090], C3 err=4.3 deg (p=0.004) -> passes_all=True
- baseline successor accuracy (argmax among days_of_week tokens): 0.29 (n=14; mean prob on days_of_week tokens 0.03)
- baseline predecessor accuracy (argmax among days_of_week tokens): 0.14 (n=14; mean prob on days_of_week tokens 0.03)

**Decision (pre-registered rule A.5):** Months PRESENT: gate concept = months on this model.

Runtime: 177 s on cpu. Code: commit 810b31a2c6b4148673dd2aea2cce45ea3052fedd (dirty tree: False).
