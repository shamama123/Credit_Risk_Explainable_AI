"""Build the modelling population and the vintage view.

Filters the typed loans to issues from 2012 to 2015 (D-002), records the
count at every step, and charts the default rate by issue quarter.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TYPED = ROOT / "data" / "processed" / "loans_typed.parquet"
POPULATION = ROOT / "data" / "processed" / "population.parquet"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
FIRST_YEAR, LAST_YEAR = 2012, 2015


def step(name: str, df: pd.DataFrame) -> dict:
    return {
        "step": name,
        "loans": len(df),
        "defaults": int(df["Default"].sum()),
        "default_rate_pct": round(100 * df["Default"].mean(), 2),
    }


def vintage_table(df: pd.DataFrame) -> pd.DataFrame:
    quarter = df["issue_d"].dt.to_period("Q")
    table = df.groupby(quarter)["Default"].agg(loans="size", default_rate="mean")
    table["default_rate_pct"] = (100 * table.pop("default_rate")).round(2)
    table.index = table.index.astype(str)
    table.index.name = "issue_quarter"
    return table


def plot_vintages(table: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.5))
    years = [int(q[:4]) for q in table.index]
    rate = table["default_rate_pct"]
    periods = [
        ("Train 2012-2014", FIRST_YEAR, LAST_YEAR - 1, "#dbe9f6"),
        ("Out-of-time test 2015", LAST_YEAR, LAST_YEAR, "#fde3c8"),
    ]
    for label, start, end, colour in periods:
        idx = [i for i, y in enumerate(years) if start <= y <= end]
        ax.axvspan(idx[0] - 0.5, idx[-1] + 0.5, color=colour, zorder=0)
        weighted = (table["loans"].iloc[idx] * rate.iloc[idx]).sum() / table["loans"].iloc[idx].sum()
        ax.hlines(weighted, idx[0] - 0.5, idx[-1] + 0.5, colors="#7f7f7f", linestyles="--", linewidth=1)
        ax.text((idx[0] + idx[-1]) / 2, 1.0, f"{label}\naverage {weighted:.1f}%",
                ha="center", va="bottom", fontsize=9, transform=ax.get_xaxis_transform())
    ax.plot(range(len(table)), rate, marker="o", markersize=3, color="#1f4e79", zorder=2)
    ax.set_xticks(list(range(len(table)))[::4])
    ax.set_xticklabels(table.index[::4], rotation=45, ha="right")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Default rate (%)")
    ax.set_title("Default rate by issue quarter, Lending Club 2007-2018", pad=34)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(TYPED)
    steps = [step("All loans in the dataset", df)]

    bad_target = ~df["Default"].isin([0, 1])
    if bad_target.any():
        raise ValueError(f"{bad_target.sum()} rows have a target other than 0 or 1")
    steps.append(step("Target is 0 or 1", df))

    years = df["issue_d"].dt.year
    pop = df[(years >= FIRST_YEAR) & (years <= LAST_YEAR)].copy()
    steps.append(step(f"Issued {FIRST_YEAR} to {LAST_YEAR}", pop))

    pop_years = pop["issue_d"].dt.year
    steps.append(step(f"  of which train ({FIRST_YEAR} to {LAST_YEAR - 1})", pop[pop_years < LAST_YEAR]))
    steps.append(step(f"  of which out-of-time test ({LAST_YEAR})", pop[pop_years == LAST_YEAR]))

    FIGURES.mkdir(parents=True, exist_ok=True)
    (REPORTS / "tables").mkdir(parents=True, exist_ok=True)
    steps_df = pd.DataFrame(steps)
    steps_df.to_csv(REPORTS / "tables" / "population_steps.csv", index=False)
    pop.to_parquet(POPULATION, index=False)

    vintages = vintage_table(df)
    vintages.to_csv(REPORTS / "tables" / "vintage_by_quarter.csv")
    plot_vintages(vintages, FIGURES / "vintage_default_rate.png")

    print(steps_df.to_string(index=False))
    print("\nDefault rate by issue quarter:")
    print(vintages.to_string())
    print(f"\nSaved {POPULATION.relative_to(ROOT)}, reports/tables/population_steps.csv,")
    print("reports/tables/vintage_by_quarter.csv and reports/figures/vintage_default_rate.png")


if __name__ == "__main__":
    main()
