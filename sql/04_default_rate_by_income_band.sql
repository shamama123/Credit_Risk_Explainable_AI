-- Default rate by annual income band, training years only (D-002).
-- Income is capped at the training 99.9th percentile by the cleaner (D-009).
WITH banded AS (
    SELECT
        CASE
            WHEN revenue <  30000 THEN '1: under 30k'
            WHEN revenue <  50000 THEN '2: 30k to 50k'
            WHEN revenue <  75000 THEN '3: 50k to 75k'
            WHEN revenue < 100000 THEN '4: 75k to 100k'
            WHEN revenue < 150000 THEN '5: 100k to 150k'
            ELSE                       '6: 150k and over'
        END AS income_band,
        is_default
    FROM loans
    WHERE substr(issue_d, 1, 4) <= :train_last_year
)
SELECT
    income_band,
    COUNT(*)                                        AS loans,
    SUM(is_default)                                 AS defaults,
    ROUND(100.0 * SUM(is_default) / COUNT(*), 2)    AS default_rate_pct
FROM banded
GROUP BY income_band
ORDER BY income_band;
