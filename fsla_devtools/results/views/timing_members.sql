-- One row per member in an independent timing session, including failures.
-- The headline is the median of worker medians. Dispersion over calls and the spread
-- across worker medians are separate. Provenance is keyed by the entry's Bazel label.
CREATE VIEW timing_members AS
SELECT target, key, utc, run, session, instrument, trace, timer, sampling, protocol, rounds, reps, processes, split, clock_before, clock_after, member,
       owner,
       rtrim(substr(owner, 1, instr(owner, ':') - 1), '/') AS label,
       substr(owner, instr(owner, ':') + 1) AS arm,
       cell, COALESCE((SELECT canonical FROM cell_names WHERE stored = cell), cell) AS canonical_cell, level, status, error, device, torch, pooled_ms, iqr_ms, spread_ms,
       json_extract(provenance, '$.checkouts."' || owner || '".git_sha') AS git_sha,
       json_extract(provenance, '$.checkouts."' || owner || '".diff_sha256') AS diff_sha256,
       json_extract(provenance, '$.checkouts."' || owner || '".checkout') AS checkout
FROM (SELECT s.label AS target, s.key, s.utc, s.provenance,
             s.run AS run,
             json_extract(s.output, '$.session') AS session,
             json_extract(s.output, '$.instrument') AS instrument,
             json_extract(s.output, '$.protocol') AS protocol,
             json_extract(s.output, '$.trace') AS trace,
             json_extract(s.semantics, '$.timer') AS timer,
             json_extract(s.semantics, '$.sampling') AS sampling,
             json_extract(s.output, '$.rounds') AS rounds,
             json_extract(s.output, '$.reps') AS reps,
             json_extract(s.output, '$.processes_per_member') AS processes,
             json_extract(s.output, '$.split') AS split,
             json_extract(s.output, '$.clock.before') AS clock_before,
             json_extract(s.output, '$.clock.after') AS clock_after,
             json_extract(m.value, '$.id') AS member,
             json_extract(m.value, '$.owner') AS owner,
             json_extract(m.value, '$.cell') AS cell,
             json_extract(m.value, '$.status') AS status,
             json_extract(m.value, '$.error') AS error,
             json_extract(m.value, '$.built.level') AS level,
             json_extract(m.value, '$.built.device') AS device,
             json_extract(m.value, '$.built.torch') AS torch,
             json_extract(m.value, '$.pooled.gpu_ms') AS pooled_ms,
             json_extract(m.value, '$.pooled.gpu_iqr_ms') AS iqr_ms,
             json_extract(m.value, '$.pooled.spread_ms') AS spread_ms
      FROM samples s, json_each(s.output, '$.members') m
      WHERE s.ok AND json_extract(s.semantics, '$.protocol') = 'independent/v1'
        AND json_extract(s.output, '$.protocol') = 'independent/v1'
        AND json_extract(s.output, '$.processes_per_member') = json_extract(s.semantics, '$.processes_per_member')
        AND json_type(s.output, '$.members') = 'array' AND json_type(s.output, '$.samples') = 'array');
