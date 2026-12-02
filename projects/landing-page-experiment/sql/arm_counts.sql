-- DuckDB. Run from the landing-page-experiment directory after fetching the data.
WITH exposures AS (
    SELECT user_id, "group" AS arm, landing_page, converted,
           COUNT(*) OVER (PARTITION BY user_id) AS user_rows
    FROM read_csv_auto('data/ab_data.csv')
)
SELECT arm, COUNT(*) AS users, SUM(converted) AS conversions
FROM exposures
WHERE user_rows = 1
  AND ((arm = 'control' AND landing_page = 'old_page')
    OR (arm = 'treatment' AND landing_page = 'new_page'))
GROUP BY arm
ORDER BY arm;
