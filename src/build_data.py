"""Rebuild every data file from the raw download with one command.

Runs the steps in order: download (skipped if the file is already
verified), typed load, population, cleaning, SQLite database.
"""
from src import build_database, clean, download, load, population

STEPS = [
    ("download", download.main),
    ("typed load", load.main),
    ("population", population.main),
    ("cleaning", clean.main),
    ("database", build_database.main),
]


def main() -> None:
    for i, (name, step) in enumerate(STEPS, start=1):
        print(f"\n=== Step {i}/{len(STEPS)}: {name} ===")
        step()
    print("\nAll data rebuilt from raw.")


if __name__ == "__main__":
    main()
