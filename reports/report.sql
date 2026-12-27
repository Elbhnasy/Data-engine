-- name: Most common error
SELECT error_type, count(*) AS errors
FROM read_csv('records/review-log.csv', header = true, all_varchar = true)
WHERE error_type <> 'ok'
GROUP BY error_type ORDER BY errors DESC, error_type;

-- name: Rejected images
SELECT count(DISTINCT image) FILTER (WHERE error_type <> 'ok') AS rejected,
       count(DISTINCT image) AS reviewed,
       round(100.0 * rejected / reviewed, 1) AS rejected_pct
FROM read_csv('records/review-log.csv', header = true, all_varchar = true);

-- name: Open issues
SELECT count(*) AS open_issues
FROM read_csv('records/review-log.csv', header = true, all_varchar = true)
WHERE status = 'open';

-- name: Seconds per accepted image
SELECT method, count(*) AS images, count(*) FILTER (WHERE accepted = 'yes') AS accepted,
       round(sum(CAST(seconds AS DOUBLE)) / nullif(count(*) FILTER (WHERE accepted = 'yes'), 0), 1) AS sec_per_accepted
FROM read_csv('records/label-cost.csv', header = true, all_varchar = true)
GROUP BY method ORDER BY method;
