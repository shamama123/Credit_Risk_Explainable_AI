-- Default rate and share of loans by stated purpose, training years only (D-002).
-- Rate relative to the training average shows which purposes carry more risk.
WITH by_purpose AS (
    SELECT
        purpose,
        COUNT(*)        AS loans,
        SUM(is_default) AS defaults
    FROM loans
    WHERE substr(issue_d, 1, 4) <= :train_last_year
    GROUP BY purpose
)
SELECT
    purpose,
    loans,
    defaults,
    ROUND(100.0 * loans / SUM(loans) OVER (), 2)                  AS share_of_loans_pct,
    ROUND(100.0 * defaults / loans, 2)                            AS default_rate_pct,
    ROUND((1.0 * defaults / loans)
          / (1.0 * SUM(defaults) OVER () / SUM(loans) OVER ()), 2) AS relative_to_average
FROM by_purpose
ORDER BY default_rate_pct DESC;
