-- Default rate by US state, training years only (D-002). Geography is not a model
-- feature (D-008); this query describes the spread for the fairness checks.
-- States with fewer than 1,000 training loans are left out: their rates are too noisy.
WITH by_state AS (
    SELECT
        addr_state,
        COUNT(*)        AS loans,
        SUM(is_default) AS defaults
    FROM loans
    WHERE substr(issue_d, 1, 4) <= :train_last_year
    GROUP BY addr_state
    HAVING COUNT(*) >= 1000
)
SELECT
    RANK() OVER (ORDER BY 1.0 * defaults / loans DESC) AS risk_rank,
    addr_state,
    loans,
    defaults,
    ROUND(100.0 * defaults / loans, 2) AS default_rate_pct
FROM by_state
ORDER BY risk_rank;
