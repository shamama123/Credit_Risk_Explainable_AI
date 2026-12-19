-- Default rate by issue quarter, training years only (D-002: 2015 is held out).
-- The change on the previous quarter shows how stable the rate is over time.
WITH quarterly AS (
    SELECT
        substr(issue_d, 1, 4) || '-Q' || ((CAST(substr(issue_d, 6, 2) AS INTEGER) + 2) / 3) AS issue_quarter,
        COUNT(*)        AS loans,
        SUM(is_default) AS defaults
    FROM loans
    WHERE substr(issue_d, 1, 4) <= :train_last_year
    GROUP BY issue_quarter
)
SELECT
    issue_quarter,
    loans,
    defaults,
    ROUND(100.0 * defaults / loans, 2) AS default_rate_pct,
    ROUND(100.0 * defaults / loans
          - LAG(100.0 * defaults / loans) OVER (ORDER BY issue_quarter), 2) AS change_pct_points
FROM quarterly
ORDER BY issue_quarter;
