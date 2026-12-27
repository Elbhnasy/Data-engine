-- name: Quality per platform
SELECT platform, count(DISTINCT image) AS images,
       count(DISTINCT image) FILTER (WHERE error_type <> 'ok') AS with_errors,
       round(100.0 * with_errors / images, 1) AS error_pct
FROM read_csv('records/issues.csv', header = true, all_varchar = true)
GROUP BY platform ORDER BY platform;

-- name: Error types
SELECT platform, error_type, severity, count(*) AS issues
FROM read_csv('records/issues.csv', header = true, all_varchar = true)
WHERE error_type <> 'ok'
GROUP BY ALL ORDER BY issues DESC, platform, error_type;

-- name: Productivity per annotator
WITH per_image AS (
  SELECT annotator, image, max(CAST(seconds AS DOUBLE)) AS seconds, bool_and(error_type = 'ok') AS clean
  FROM read_csv('records/issues.csv', header = true, all_varchar = true) GROUP BY annotator, image)
SELECT annotator, count(*) AS images, round(median(seconds), 1) AS median_seconds,
       count(*) FILTER (WHERE clean) AS clean_images,
       round(3600.0 * count(*) FILTER (WHERE clean) / nullif(sum(seconds), 0), 1) AS clean_images_per_hour
FROM per_image GROUP BY annotator ORDER BY annotator;

-- name: Open issues by rule
SELECT rule, count(*) AS open_issues
FROM read_csv('records/issues.csv', header = true, all_varchar = true)
WHERE status = 'open' GROUP BY rule ORDER BY open_issues DESC, rule;
