-- Default rate by credit score band of 20 points, training years only (D-002).
-- The lowest band starts at 660: Lending Club's minimum score (selection bias, D-009).
WITH banded AS (
    SELECT
        CAST((fico_n - 660) / 20 AS INTEGER) AS band,
        is_default
    FROM loans
    WHERE substr(issue_d, 1, 4) <= :train_last_year
)
SELECT
    (660 + 20 * band) || ' to ' || (679 + 20 * band) AS fico_band,
    COUNT(*)                                         AS loans,
    SUM(is_default)                                  AS defaults,
    ROUND(100.0 * SUM(is_default) / COUNT(*), 2)     AS default_rate_pct
FROM banded
GROUP BY band
ORDER BY band;
