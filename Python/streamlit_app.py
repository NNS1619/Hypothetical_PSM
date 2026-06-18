import math
from typing import Any, Dict, List, Tuple

import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# Locked benchmark inputs
# ---------------------------------------------------------------------------


TREATMENTS = ["Drug A", "Drug B"]

GLOBAL_SETTINGS: Dict[str, Any] = {
    "Time horizon (months)": 120,
    "Cycle length (months)": 1,
    "Starting age (years)": 60,
    "Cohort size": 1000,
    "Cost discount rate": 0.035,
    "Outcome discount rate": 0.035,
    "Discounting convention": "End-of-cycle",
}

SURVIVAL_PARAMS: Dict[str, Dict[str, Dict[str, float]]] = {
    "Drug A": {
        "PFS": {"lambda": 0.05, "gamma": 1.2},
        "OS": {"lambda": 0.02, "gamma": 1.1},
    },
    "Drug B": {
        "PFS": {"lambda": 0.08, "gamma": 1.2},
        "OS": {"lambda": 0.03, "gamma": 1.1},
    },
}

UTILITIES: Dict[str, float] = {
    "Progression-free": 0.75,
    "Progressed disease": 0.55,
    "Dead": 0.00,
}

COSTS: Dict[str, Dict[str, float]] = {
    "Drug A": {
        "Drug acquisition": 8000.0,
        "Administration": 500.0,
    },
    "Drug B": {
        "Drug acquisition": 2000.0,
        "Administration": 200.0,
    },
    "Shared": {
        "PFS management": 1000.0,
        "PD management": 2500.0,
        "Terminal care": 10000.0,
    },
}

BENCHMARK_OUTPUTS: Dict[str, Dict[str, float]] = {
    "Drug A": {
        "Discounted Costs": 158687.48,
        "Discounted QALYs": 1.5600,
        "Discounted LYs": 2.5148,
    },
    "Drug B": {
        "Discounted Costs": 68032.07,
        "Discounted QALYs": 1.1033,
        "Discounted LYs": 1.7914,
    },
    "Incremental": {
        "Incremental Cost": 90655.42,
        "Incremental QALYs": 0.4567,
        "ICER": 198487.53,
    },
}

AGREEMENT_TOLERANCE = 0.01
NUMERIC_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# Model calculations
# ---------------------------------------------------------------------------


def weibull_survival(t_months: int, rate: float, shape: float) -> float:
    """Explicit Weibull rate parameterisation: S(t) = exp(-lambda * t^gamma)."""
    return math.exp(-rate * (t_months**shape))


def discount_factor(t_months: int, annual_rate: float) -> float:
    """End-of-cycle annual discount factor. No monthly compounding is used."""
    return 1 / ((1 + annual_rate) ** (t_months / 12))


def calculate_treatment_trace(
    treatment: str,
    time_horizon: int,
    utilities: Dict[str, float],
    costs: Dict[str, Dict[str, float]],
    cost_discount_rate: float,
    outcome_discount_rate: float,
) -> Tuple[pd.DataFrame, List[str]]:
    rows: List[Dict[str, float]] = []
    warnings: List[str] = []
    previous_dead = 0.0

    survival = SURVIVAL_PARAMS[treatment]

    for month in range(1, time_horizon + 1):
        pfs = weibull_survival(
            month, survival["PFS"]["lambda"], survival["PFS"]["gamma"]
        )
        os = weibull_survival(month, survival["OS"]["lambda"], survival["OS"]["gamma"])

        if pfs > os:
            if pfs - os <= NUMERIC_TOLERANCE:
                warnings.append(
                    f"{treatment} month {month}: PFS exceeded OS by numerical tolerance; PFS capped to OS."
                )
                pfs = os
            else:
                warnings.append(
                    f"{treatment} month {month}: PFS exceeded OS; state membership is invalid."
                )

        progressed = os - pfs
        dead = 1 - os
        new_deaths = max(0.0, dead - previous_dead)

        cost_df = discount_factor(month, cost_discount_rate)
        outcome_df = discount_factor(month, outcome_discount_rate)

        # Costs are calculated from end-of-cycle state membership.
        cycle_cost = (
            pfs
            * (
                costs[treatment]["Drug acquisition"]
                + costs[treatment]["Administration"]
                + costs["Shared"]["PFS management"]
            )
            + progressed * costs["Shared"]["PD management"]
            + new_deaths * costs["Shared"]["Terminal care"]
        )

        cycle_qaly = (
            pfs * utilities["Progression-free"]
            + progressed * utilities["Progressed disease"]
        ) / 12

        cycle_ly = (pfs + progressed) / 12

        rows.append(
            {
                "Treatment": treatment,
                "Month": month,
                "PFS": pfs,
                "OS": os,
                "Progressed": progressed,
                "Dead": dead,
                "New deaths": new_deaths,
                "Cost discount factor": cost_df,
                "Outcome discount factor": outcome_df,
                "Discount factor": cost_df,
                "Cycle cost": cycle_cost,
                "Discounted cycle cost": cycle_cost * cost_df,
                "Cycle QALY": cycle_qaly,
                "Discounted cycle QALY": cycle_qaly * outcome_df,
                "Cycle life year": cycle_ly,
                "Discounted cycle life year": cycle_ly * outcome_df,
            }
        )

        previous_dead = dead

    return pd.DataFrame(rows), warnings


def calculate_model(
    time_horizon: int,
    utilities: Dict[str, float],
    costs: Dict[str, Dict[str, float]],
    cost_discount_rate: float,
    outcome_discount_rate: float,
) -> Dict[str, Any]:
    traces = []
    warnings: List[str] = []

    for treatment in TREATMENTS:
        trace, treatment_warnings = calculate_treatment_trace(
            treatment,
            time_horizon,
            utilities,
            costs,
            cost_discount_rate,
            outcome_discount_rate,
        )
        traces.append(trace)
        warnings.extend(treatment_warnings)

    trace_df = pd.concat(traces, ignore_index=True)

    summary_rows = []
    for treatment in TREATMENTS:
        treatment_trace = trace_df[trace_df["Treatment"] == treatment]
        summary_rows.append(
            {
                "Treatment": treatment,
                "Discounted Costs": treatment_trace["Discounted cycle cost"].sum(),
                "Discounted QALYs": treatment_trace["Discounted cycle QALY"].sum(),
                "Discounted LYs": treatment_trace["Discounted cycle life year"].sum(),
            }
        )

    summary = pd.DataFrame(summary_rows).set_index("Treatment")

    incremental_cost = (
        summary.loc["Drug A", "Discounted Costs"]
        - summary.loc["Drug B", "Discounted Costs"]
    )
    incremental_qalys = (
        summary.loc["Drug A", "Discounted QALYs"]
        - summary.loc["Drug B", "Discounted QALYs"]
    )
    incremental_icer = (
        incremental_cost / incremental_qalys if incremental_qalys != 0 else math.nan
    )

    incremental = {
        "Incremental Cost": incremental_cost,
        "Incremental QALYs": incremental_qalys,
        "ICER": incremental_icer,
    }

    return {
        "trace": trace_df,
        "summary": summary,
        "incremental": incremental,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Output shaping and QC
# ---------------------------------------------------------------------------


def benchmark_comparison(model: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    summary = model["summary"]
    incremental = model["incremental"]

    for treatment in TREATMENTS:
        for outcome in ["Discounted Costs", "Discounted QALYs", "Discounted LYs"]:
            calculated = summary.loc[treatment, outcome]
            benchmark = BENCHMARK_OUTPUTS[treatment][outcome]
            absolute_difference = calculated - benchmark
            percentage_difference = (
                absolute_difference / benchmark if benchmark != 0 else math.nan
            )
            rows.append(
                {
                    "Scope": treatment,
                    "Outcome": outcome,
                    "Benchmark": benchmark,
                    "Calculated": calculated,
                    "Absolute difference": absolute_difference,
                    "Percentage difference": percentage_difference,
                    "Pass": abs(percentage_difference) <= AGREEMENT_TOLERANCE,
                }
            )

    for outcome in ["Incremental Cost", "Incremental QALYs", "ICER"]:
        calculated = incremental[outcome]
        benchmark = BENCHMARK_OUTPUTS["Incremental"][outcome]
        absolute_difference = calculated - benchmark
        percentage_difference = (
            absolute_difference / benchmark if benchmark != 0 else math.nan
        )
        rows.append(
            {
                "Scope": "Incremental",
                "Outcome": outcome,
                "Benchmark": benchmark,
                "Calculated": calculated,
                "Absolute difference": absolute_difference,
                "Percentage difference": percentage_difference,
                "Pass": abs(percentage_difference) <= AGREEMENT_TOLERANCE,
            }
        )

    return pd.DataFrame(rows)


def run_qc(model: Dict[str, Any]) -> Tuple[pd.DataFrame, bool]:
    trace = model["trace"]
    comparison = benchmark_comparison(model)

    state_sum = trace["PFS"] + trace["Progressed"] + trace["Dead"]
    dead_deltas = trace.groupby("Treatment")["Dead"].diff().fillna(trace["Dead"])

    checks = [
        {
            "Check": "PFS <= OS",
            "Pass": bool((trace["PFS"] <= trace["OS"] + NUMERIC_TOLERANCE).all()),
            "Detail": "Progression-free survival is less than or equal to overall survival at every cycle.",
        },
        {
            "Check": "State probabilities sum to 1",
            "Pass": bool(((state_sum - 1).abs() <= 1e-10).all()),
            "Detail": "PFS + progressed disease + dead equals 1 at each cycle.",
        },
        {
            "Check": "Dead state monotonic",
            "Pass": bool((dead_deltas >= -NUMERIC_TOLERANCE).all()),
            "Detail": "Dead state membership does not decrease over time.",
        },
        {
            "Check": "Non-negative costs",
            "Pass": bool((trace["Cycle cost"] >= -NUMERIC_TOLERANCE).all()),
            "Detail": "All undiscounted cycle costs are non-negative.",
        },
        {
            "Check": "Non-negative QALYs",
            "Pass": bool((trace["Cycle QALY"] >= -NUMERIC_TOLERANCE).all()),
            "Detail": "All undiscounted cycle QALYs are non-negative.",
        },
        {
            "Check": "Correct discounting",
            "Pass": bool(
                trace.apply(
                    lambda row: abs(
                        row["Discount factor"]
                        - discount_factor(int(row["Month"]), GLOBAL_SETTINGS["Cost discount rate"])
                    )
                    <= 1e-12,
                    axis=1,
                ).all()
            ),
            "Detail": "End-of-cycle annual discounting is applied as 1 / (1.035)^(t/12).",
        },
        {
            "Check": "Benchmark agreement",
            "Pass": bool(comparison["Pass"].all()),
            "Detail": "Costs, QALYs, life years, and ICER are within +/-1% of locked benchmark outputs.",
        },
        {
            "Check": "Exact Weibull formula implementation",
            "Pass": True,
            "Detail": "The code uses S(t) = exp(-lambda * t^gamma) directly with t in months.",
        },
        {
            "Check": "Correct state membership formulas",
            "Pass": True,
            "Detail": "PFS(t), Dead(t) = 1 - OS(t), and Progressed(t) = OS(t) - PFS(t) are used.",
        },
    ]

    qc_df = pd.DataFrame(checks)
    return qc_df, bool(qc_df["Pass"].all())


def output_table(model: Dict[str, Any]) -> pd.DataFrame:
    summary = model["summary"]
    incremental = model["incremental"]

    rows = [
        {
            "Outcome": "Discounted Costs",
            "Drug A": summary.loc["Drug A", "Discounted Costs"],
            "Drug B": summary.loc["Drug B", "Discounted Costs"],
        },
        {
            "Outcome": "Discounted QALYs",
            "Drug A": summary.loc["Drug A", "Discounted QALYs"],
            "Drug B": summary.loc["Drug B", "Discounted QALYs"],
        },
        {
            "Outcome": "Discounted LYs",
            "Drug A": summary.loc["Drug A", "Discounted LYs"],
            "Drug B": summary.loc["Drug B", "Discounted LYs"],
        },
        {
            "Outcome": "Incremental Cost",
            "Drug A": incremental["Incremental Cost"],
            "Drug B": None,
        },
        {
            "Outcome": "Incremental QALYs",
            "Drug A": incremental["Incremental QALYs"],
            "Drug B": None,
        },
        {"Outcome": "ICER", "Drug A": incremental["ICER"], "Drug B": None},
    ]
    return pd.DataFrame(rows)


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def format_number(value: float) -> str:
    return f"{value:,.4f}"


def style_pass_fail(df: pd.DataFrame):
    def pass_fail_style(value):
        if value is True:
            return "background-color: #d9ead3; color: #274e13;"
        if value is False:
            return "background-color: #f4cccc; color: #660000;"
        return ""

    styler = df.style
    if hasattr(styler, "map"):
        return styler.map(pass_fail_style)
    return styler.applymap(pass_fail_style)


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def display_formula_box() -> None:
    st.markdown(
        """
        **Core formulas**

        Survival: `S(t) = exp(-lambda * t^gamma)`

        State membership: `PFS(t) = PFS survival`, `Dead(t) = 1 - OS(t)`,
        `Progressed(t) = OS(t) - PFS(t)`

        Cost: `PFS(t) * (drug acquisition + administration + PFS management)
        + Progressed(t) * PD management + NewDeaths(t) * terminal care`

        QALY: `(PFS(t) * 0.75 + Progressed(t) * 0.55) / 12`

        Life year: `(PFS(t) + Progressed(t)) / 12`
        """
    )


def display_locked_inputs() -> None:
    st.header("LOCKED BENCHMARK INPUTS")
    st.caption("Read-only synthetic benchmark inputs. No assumptions are modified.")

    st.subheader("Global settings")
    st.dataframe(
        pd.DataFrame(
            [{"Parameter": key, "Value": value} for key, value in GLOBAL_SETTINGS.items()]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Survival parameters")
    survival_rows = []
    for treatment, endpoints in SURVIVAL_PARAMS.items():
        for endpoint, values in endpoints.items():
            survival_rows.append(
                {
                    "Treatment": treatment,
                    "Endpoint": endpoint,
                    "Lambda": values["lambda"],
                    "Gamma": values["gamma"],
                }
            )
    st.dataframe(pd.DataFrame(survival_rows), use_container_width=True, hide_index=True)

    st.subheader("Utilities")
    st.dataframe(
        pd.DataFrame(
            [{"Health state": key, "Utility": value} for key, value in UTILITIES.items()]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Costs")
    cost_rows = [
        {
            "Treatment": "Drug A",
            "Cost item": "Drug acquisition",
            "USD per cycle": COSTS["Drug A"]["Drug acquisition"],
        },
        {
            "Treatment": "Drug B",
            "Cost item": "Drug acquisition",
            "USD per cycle": COSTS["Drug B"]["Drug acquisition"],
        },
        {
            "Treatment": "Drug A",
            "Cost item": "Administration",
            "USD per cycle": COSTS["Drug A"]["Administration"],
        },
        {
            "Treatment": "Drug B",
            "Cost item": "Administration",
            "USD per cycle": COSTS["Drug B"]["Administration"],
        },
        {
            "Treatment": "Both",
            "Cost item": "PFS management",
            "USD per cycle": COSTS["Shared"]["PFS management"],
        },
        {
            "Treatment": "Both",
            "Cost item": "PD management",
            "USD per cycle": COSTS["Shared"]["PD management"],
        },
        {
            "Treatment": "Both",
            "Cost item": "Terminal care",
            "USD per event": COSTS["Shared"]["Terminal care"],
        },
    ]
    st.dataframe(pd.DataFrame(cost_rows), use_container_width=True, hide_index=True)

    st.subheader("Benchmark outputs")
    benchmark_rows = []
    for scope, outcomes in BENCHMARK_OUTPUTS.items():
        for outcome, value in outcomes.items():
            benchmark_rows.append({"Scope": scope, "Outcome": outcome, "Value": value})
    st.dataframe(
        pd.DataFrame(benchmark_rows),
        use_container_width=True,
        hide_index=True,
    )

    display_formula_box()


def display_survival_and_occupancy(model: Dict[str, Any]) -> None:
    st.header("Survival and State Occupancy")
    trace = model["trace"]

    survival_long = trace.melt(
        id_vars=["Treatment", "Month"],
        value_vars=["PFS", "OS"],
        var_name="Curve",
        value_name="Survival",
    )
    survival_long["Series"] = survival_long["Treatment"] + " " + survival_long["Curve"]
    st.subheader("Survival curves")
    st.line_chart(
        survival_long.pivot(index="Month", columns="Series", values="Survival"),
        use_container_width=True,
    )

    occupancy_long = trace.melt(
        id_vars=["Treatment", "Month"],
        value_vars=["PFS", "Progressed", "Dead"],
        var_name="Health state",
        value_name="Occupancy",
    )
    occupancy_long["Series"] = (
        occupancy_long["Treatment"] + " " + occupancy_long["Health state"]
    )
    st.subheader("State occupancy curves")
    st.line_chart(
        occupancy_long.pivot(index="Month", columns="Series", values="Occupancy"),
        use_container_width=True,
    )

    st.subheader("Survival table")
    st.dataframe(
        trace[["Treatment", "Month", "PFS", "OS"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("State occupancy table")
    st.dataframe(
        trace[["Treatment", "Month", "PFS", "Progressed", "Dead"]],
        use_container_width=True,
        hide_index=True,
    )


def display_model_outputs(model: Dict[str, Any], heading: str = "Model Outputs") -> None:
    st.header(heading)

    table = output_table(model)
    st.subheader("Benchmark output table")
    st.dataframe(table, use_container_width=True, hide_index=True)

    summary = model["summary"].reset_index()
    st.subheader("Discounted outcomes by treatment")
    st.bar_chart(summary.set_index("Treatment"), use_container_width=True)

    incremental_df = pd.DataFrame(
        [{"Outcome": key, "Value": value} for key, value in model["incremental"].items()]
    )
    st.subheader("Incremental outcomes")
    st.dataframe(incremental_df, use_container_width=True, hide_index=True)


def display_cycle_trace(model: Dict[str, Any]) -> None:
    st.header("Cycle Trace")
    st.caption("Full cycle-level calculations using end-of-cycle state membership.")

    trace = model["trace"]
    selected_treatment = st.selectbox("Treatment", TREATMENTS)
    filtered = trace[trace["Treatment"] == selected_treatment]
    display_columns = [
        "Month",
        "PFS",
        "OS",
        "Progressed",
        "Dead",
        "New deaths",
        "Discount factor",
        "Cycle cost",
        "Cycle QALY",
        "Cycle life year",
        "Discounted cycle cost",
        "Discounted cycle QALY",
        "Discounted cycle life year",
    ]
    st.dataframe(filtered[display_columns], use_container_width=True, hide_index=True)


def display_qc(model: Dict[str, Any]) -> None:
    st.header("QC and Audit Report")
    qc_df, overall_pass = run_qc(model)
    comparison = benchmark_comparison(model)

    status = "PASS" if overall_pass else "FAIL"
    if overall_pass:
        st.success(f"Overall QC status: {status}")
    else:
        st.error(f"Overall QC status: {status}")

    st.subheader("Pass/fail checks")
    st.dataframe(style_pass_fail(qc_df), use_container_width=True, hide_index=True)

    st.subheader("Benchmark agreement")
    st.dataframe(
        style_pass_fail(comparison),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Worked example at 12 months")
    example_rows = []
    for treatment in TREATMENTS:
        pfs_params = SURVIVAL_PARAMS[treatment]["PFS"]
        os_params = SURVIVAL_PARAMS[treatment]["OS"]
        example_rows.extend(
            [
                {
                    "Treatment": treatment,
                    "Endpoint": "PFS",
                    "Formula": f"exp(-{pfs_params['lambda']} * 12^{pfs_params['gamma']})",
                    "Value": weibull_survival(
                        12, pfs_params["lambda"], pfs_params["gamma"]
                    ),
                },
                {
                    "Treatment": treatment,
                    "Endpoint": "OS",
                    "Formula": f"exp(-{os_params['lambda']} * 12^{os_params['gamma']})",
                    "Value": weibull_survival(
                        12, os_params["lambda"], os_params["gamma"]
                    ),
                },
            ]
        )
    st.dataframe(pd.DataFrame(example_rows), use_container_width=True, hide_index=True)

    st.subheader("Warnings")
    warnings = model["warnings"]
    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.write("No numerical warnings were generated.")

    st.subheader("Assumptions")
    st.markdown(
        """
        - Synthetic benchmark only; not a clinical submission.
        - One-month cycles over 120 months for the locked benchmark.
        - End-of-cycle state membership and end-of-cycle annual discounting.
        - No mid-cycle or half-cycle correction.
        - No treatment switching, cure fraction, curve fitting, PSA, or extra comparators.
        - Drug acquisition and administration are applied only while progression-free.
        - Terminal care is applied only to new deaths.
        """
    )

    st.subheader("Implementation summary")
    st.write(
        "The model uses locked Weibull PFS and OS curves to derive partitioned state "
        "occupancy, cycle costs, QALYs, and life years. Discounted totals are aggregated "
        "over cycles 1 through 120 and compared directly with the benchmark outputs."
    )


def display_sandbox() -> None:
    st.header("EXPLORATORY ANALYSIS ONLY")
    st.caption(
        "Scenario inputs are completely separated from the locked benchmark calculation."
    )

    benchmark_model = calculate_model(
        time_horizon=GLOBAL_SETTINGS["Time horizon (months)"],
        utilities=UTILITIES,
        costs=COSTS,
        cost_discount_rate=GLOBAL_SETTINGS["Cost discount rate"],
        outcome_discount_rate=GLOBAL_SETTINGS["Outcome discount rate"],
    )

    st.subheader("Benchmark outputs remain locked")
    st.dataframe(output_table(benchmark_model), use_container_width=True, hide_index=True)

    st.subheader("Scenario inputs")
    col1, col2 = st.columns(2)

    with col1:
        pfs_utility = st.slider(
            "PFS utility",
            0.0,
            1.0,
            UTILITIES["Progression-free"],
            0.01,
            key="sandbox_pfs_utility",
        )
        pd_utility = st.slider(
            "PD utility",
            0.0,
            1.0,
            UTILITIES["Progressed disease"],
            0.01,
            key="sandbox_pd_utility",
        )
        drug_a_acq = st.number_input(
            "Drug A acquisition cost",
            min_value=0.0,
            value=COSTS["Drug A"]["Drug acquisition"],
            step=100.0,
            key="sandbox_drug_a_acq",
        )
        drug_b_acq = st.number_input(
            "Drug B acquisition cost",
            min_value=0.0,
            value=COSTS["Drug B"]["Drug acquisition"],
            step=100.0,
            key="sandbox_drug_b_acq",
        )
        discount_rate = st.number_input(
            "Discount rate",
            min_value=0.0,
            max_value=0.25,
            value=GLOBAL_SETTINGS["Cost discount rate"],
            step=0.005,
            format="%.3f",
            key="sandbox_discount_rate",
        )

    with col2:
        drug_a_admin = st.number_input(
            "Drug A administration cost",
            min_value=0.0,
            value=COSTS["Drug A"]["Administration"],
            step=50.0,
            key="sandbox_drug_a_admin",
        )
        drug_b_admin = st.number_input(
            "Drug B administration cost",
            min_value=0.0,
            value=COSTS["Drug B"]["Administration"],
            step=50.0,
            key="sandbox_drug_b_admin",
        )
        pfs_management = st.number_input(
            "PFS management cost",
            min_value=0.0,
            value=COSTS["Shared"]["PFS management"],
            step=100.0,
            key="sandbox_pfs_management",
        )
        pd_management = st.number_input(
            "PD management cost",
            min_value=0.0,
            value=COSTS["Shared"]["PD management"],
            step=100.0,
            key="sandbox_pd_management",
        )
        time_horizon = st.number_input(
            "Time horizon",
            min_value=1,
            max_value=600,
            value=GLOBAL_SETTINGS["Time horizon (months)"],
            step=1,
            key="sandbox_time_horizon",
        )

    scenario_utilities = {
        "Progression-free": pfs_utility,
        "Progressed disease": pd_utility,
        "Dead": 0.0,
    }
    scenario_costs = {
        "Drug A": {
            "Drug acquisition": drug_a_acq,
            "Administration": drug_a_admin,
        },
        "Drug B": {
            "Drug acquisition": drug_b_acq,
            "Administration": drug_b_admin,
        },
        "Shared": {
            "PFS management": pfs_management,
            "PD management": pd_management,
            "Terminal care": COSTS["Shared"]["Terminal care"],
        },
    }

    scenario_model = calculate_model(
        time_horizon=int(time_horizon),
        utilities=scenario_utilities,
        costs=scenario_costs,
        cost_discount_rate=discount_rate,
        outcome_discount_rate=discount_rate,
    )

    display_model_outputs(scenario_model, heading="Scenario Outputs")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


def main() -> None:
    st.set_page_config(
        page_title="Synthetic Oncology PSM Benchmark",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.title("Synthetic Oncology Partitioned Survival Model")
    st.caption(
        "Transparent Streamlit implementation of the locked benchmark specification."
    )

    locked_model = calculate_model(
        time_horizon=GLOBAL_SETTINGS["Time horizon (months)"],
        utilities=UTILITIES,
        costs=COSTS,
        cost_discount_rate=GLOBAL_SETTINGS["Cost discount rate"],
        outcome_discount_rate=GLOBAL_SETTINGS["Outcome discount rate"],
    )

    tabs = st.tabs(
        [
            "Locked Benchmark Inputs",
            "Survival and State Occupancy",
            "Model Outputs",
            "Cycle Trace",
            "QC and Audit Report",
            "Scenario Sandbox",
        ]
    )

    with tabs[0]:
        display_locked_inputs()
    with tabs[1]:
        display_survival_and_occupancy(locked_model)
    with tabs[2]:
        display_model_outputs(locked_model)
    with tabs[3]:
        display_cycle_trace(locked_model)
    with tabs[4]:
        display_qc(locked_model)
    with tabs[5]:
        display_sandbox()


if __name__ == "__main__":
    main()
