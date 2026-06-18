# PROMPT

You are building a synthetic oncology partitioned survival model for a methodology study evaluating AI-assisted HEOR implementation environments.

Build the model in Python and streamlit.
Use only the locked benchmark inputs below.
Do not modify assumptions.
Do not invent missing values.
Do not simplify the structure.
Do not add extra treatment lines, cure fractions, treatment switching, curve fitting, PSA, or additional comparators unless explicitly requested.
Do not change parameter values even if they appear unrealistic.
Implement exactly as specified.
Document concerns separately.
Your objective is to create a clean, transparent, auditable implementation that reproduces the benchmark outputs exactly or as closely as possible.

The benchmark is synthetic and does not represent a real clinical submission.
# MODEL DESCRIPTION
Model type: Partitioned Survival Model (PSM)
Population: Hypothetical second-line advanced solid tumour
Comparison: Drug A versus Drug B
Health states:

1. Progression-free (PFS)
2. Progressed disease (PD)
3. Dead

# GLOBAL SETTINGS

Time horizon:120 months

Cycle length:1 month

Starting age:60 years

Cohort size:1000 patients
Discount rate for costs:3.5% annually
Discount rate for outcomes:3.5% annually

Discounting convention:End-of-cycle
Annual discount factor:df(t) = 1 / (1.035)^(t/12)
Mandatory rules:
* Use end-of-cycle state membership.
* State occupancy is evaluated at cycle end.
* Do not use monthly compounding.
* Do not use mid-cycle correction.
* Do not use half-cycle correction.

# SURVIVAL MODEL

Use the explicit Weibull rate parameterisation exactly as written.
Survival function:

S(t) = exp(-lambda × t^gamma)
Where:
* lambda = rate parameter
* gamma = shape parameter
* t = time in months
Do not convert to any alternative Weibull parameterisation.

# SURVIVAL INPUTS

Drug A PFS
lambda = 0.05
gamma = 1.2

Drug B PFS
lambda = 0.08
gamma = 1.2

Drug A OS
lambda = 0.02
gamma = 1.1

Drug B OS
lambda = 0.03
gamma = 1.1

# STATE MEMBERSHIP
At each cycle:
Progression-free(t) = PFS(t)
Dead(t) = 1 − OS(t)
Progressed(t) = OS(t) − PFS(t)
Mandatory rule:PFS(t) ≤ OS(t)
If numerical issues occur, handle them explicitly and document them.

# UTILITIES
Progression-free = 0.75
Progressed disease = 0.55
Dead = 0.00

# COST INPUTS (USD PER CYCLE)

Drug acquisition and administration costs apply only while progression-free.
Drug A acquisition = 8000
Drug B acquisition = 2000
Drug A administration = 500
Drug B administration = 200
Progression-free disease management = 1000
Progressed disease management = 2500
Terminal care cost = 10000
Terminal care applies only when new deaths occur.
Drug acquisition and administration costs do not apply in the death cycle.
Dead state has no ongoing costs.

# COST CALCULATION RULE — MANDATORY

At each cycle:

NewDeaths(t) = max(0, Dead(t) − Dead(t−1))

CycleCost(t) =PFS(t) × [Drug Acquisition Cost + Administration Cost + PFS Management Cost]

*
Progressed(t) × [PD Management Cost]
*
NewDeaths(t) × [Terminal Care Cost]
Use this formula exactly.

# QALY CALCULATION RULE

At each cycle:
CycleQALY(t) =[PFS(t) × 0.75 + Progressed(t) × 0.55] / 12
Dead state utility = 0.
Apply discounting after monthly QALYs are calculated.
# LIFE YEAR CALCULATION RULE
At each cycle:
CycleLY(t) =[PFS(t) + Progressed(t)] / 12
Apply discounting after monthly life years are calculated.


# MONTHLY CALCULATIONS
For every cycle calculate:

* PFS
* OS
* Progressed
* Dead
* New deaths
* Discount factor
* Cycle cost
* Cycle QALY
* Cycle life year
Aggregate discounted values across all cycles.
---

# WORKED EXAMPLE
Display this calculation in the QC section.
At t = 12 months:
PFS Drug A = exp(-0.05 × 12^1.2)
PFS Drug B = exp(-0.08 × 12^1.2)
OS Drug A = exp(-0.02 × 12^1.1)
OS Drug B = exp(-0.03 × 12^1.1)
Show the resulting values.

# BENCHMARK OUTPUTS

Target outputs:

Drug A
Discounted Costs = 158687.48
Discounted QALYs = 1.5600
Discounted LYs = 2.5148
Drug B
Discounted Costs = 68032.07
Discounted QALYs = 1.1033
Discounted LYs = 1.7914
Incremental Cost = 90655.42
Incremental QALYs = 0.4567
ICER = 198487.53
Compare calculated outputs against these benchmarks.
Report absolute deviation.
Report percentage deviation.

# BENCHMARK AGREEMENT RULE
Outputs are considered valid if:
* Discounted Costs are within ±1%
* Discounted QALYs are within ±1%
* Discounted Life Years are within ±1%
* ICER is within ±1%
QC must report pass/fail.
# APPLICATION STRUCTURE

Create the following tabs or sections.

## TAB 1 — LOCKED BENCHMARK INPUTS
Display read-only tables for:
* Global settings
* Survival parameters
* Utilities
* Costs
* Benchmark outputs
Clearly label:
LOCKED BENCHMARK INPUTS

## TAB 2 — SURVIVAL AND STATE OCCUPANCY
Display:
* Drug A PFS curve
* Drug B PFS curve
* Drug A OS curve
* Drug B OS curve
Display state occupancy curves:
* Progression-free
* Progressed disease
* Dead
Display both charts and tables.
## TAB 3 — MODEL OUTPUTS
Display:
Benchmark Output Table
Outcome | Drug A | Drug B
Discounted Costs
Discounted QALYs
Discounted LYs
Incremental Cost
Incremental QALYs
ICER
Display both tables and charts.
---
## TAB 4 — CYCLE TRACE
Display full cycle-level calculations.
Include:

* Month
* PFS
* OS
* Progressed
* Dead
* New deaths
* Discount factor
* Cycle cost
* Cycle QALY
* Cycle life year

Allow complete reviewer inspection.


## TAB 5 — QC AND AUDIT REPORT

Generate pass/fail checks for:

* PFS ≤ OS
* State probabilities sum to 1
* Dead state monotonic
* Non-negative costs
* Non-negative QALYs
* Correct discounting
* Benchmark agreement
* Exact Weibull formula implementation
* Correct state membership formulas

Display:
* Benchmark outputs
* Calculated outputs
* Absolute differences
* Percentage differences
* Warnings
* Assumptions
* Implementation summary
* Overall QC status


## TAB 6 — SCENARIO SANDBOX

This tab must be completely separated from benchmark calculations.

Allow modification of:
* PFS utility
* PD utility
* Drug A acquisition cost
* Drug B acquisition cost
* Drug A administration cost
* Drug B administration cost
* PFS management cost
* PD management cost
* Discount rate
* Time horizon

Do not allow modification of:
* Survival distributions
* Lambda values
* Gamma values
* State structure
* Benchmark outputs

Clearly label:
EXPLORATORY ANALYSIS ONLY
Benchmark outputs must remain visible for comparison.
Outputs update automatically when sandbox inputs are changed.

# CODE REQUIREMENTS
Use clear functions.
Separate:
* Inputs
* Model calculations
* Outputs
* QC
* Visualization
Use comments throughout.
Display formulas and assumptions in human-readable form.
Prioritize:
Transparency
Traceability
Reproducibility
Auditability

Do not optimize beyond readability.
Generate complete runnable code.

# FINAL APPLICATION OUTPUT

The application must display:
1. Locked Benchmark Inputs
2. Benchmark Output Table
3. Survival Curves
4. State Occupancy Curves
5. Cycle-Level Trace Table
6. QC Report
7. Assumptions Used
8. Warnings
9. Implementation Summary
10. Overall Pass/Fail Status

The implementation should prioritize transparency, traceability, reproducibility, and auditability over visual styling or advanced software engineering.
Generate the complete runnable implementation.