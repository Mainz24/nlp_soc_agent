"""Tests for R28: Ephemeral GCS staging buffer management and 7-day lifecycle rules."""

from scripts.gcs_lifecycle_guard import (
    MAX_GCS_BUFFER_MB,
    REQUIRED_PURGE_AGE_DAYS,
    STANDARD_GCS_LIFECYCLE_POLICY,
    verify_gcs_staging_config,
    verify_lifecycle_rule,
    verify_staging_buffer_size,
)


def test_r28_gcs_staging_lifecycle_rules():
    # 1. Verify standard lifecycle policy constant adheres strictly to 7-day purge and Delete action
    assert "rule" in STANDARD_GCS_LIFECYCLE_POLICY
    rules = STANDARD_GCS_LIFECYCLE_POLICY["rule"]
    assert len(rules) >= 1

    std_rule = rules[0]
    assert std_rule["action"]["type"].lower() == "delete"
    assert std_rule["condition"]["age"] == 7
    assert REQUIRED_PURGE_AGE_DAYS == 7
    assert MAX_GCS_BUFFER_MB == 100.0

    # 2. Test lifecycle rule verification function with compliant and non-compliant policies
    # Compliant 7-day purge rule
    ok, msg = verify_lifecycle_rule(STANDARD_GCS_LIFECYCLE_POLICY)
    assert ok, f"Standard policy must pass verification: {msg}"

    # Compliant rule in list format
    ok_list, _ = verify_lifecycle_rule([{"action": {"type": "Delete"}, "condition": {"age": 7}}])
    assert ok_list

    # Non-compliant: 30 days (violates 7-day requirement)
    bad_retention = {"rule": [{"action": {"type": "Delete"}, "condition": {"age": 30}}]}
    ok_bad_ret, msg_bad_ret = verify_lifecycle_rule(bad_retention)
    assert not ok_bad_ret
    assert "exceeds max limit" in msg_bad_ret

    # Non-compliant: Wrong action (e.g. SetStorageClass instead of Delete)
    wrong_action = {"rule": [{"action": {"type": "SetStorageClass"}, "condition": {"age": 7}}]}
    ok_wrong, msg_wrong = verify_lifecycle_rule(wrong_action)
    assert not ok_wrong
    assert "No Delete action rule" in msg_wrong

    # Non-compliant: Empty rules
    ok_empty, msg_empty = verify_lifecycle_rule({"rule": []})
    assert not ok_empty
    assert "no rules defined" in msg_empty

    # 3. Test staging buffer size verification (< 100 MB threshold)
    # Compliant: 50 MB
    ok_buf_50, msg_buf_50 = verify_staging_buffer_size(50 * 1024 * 1024, max_mb=100.0)
    assert ok_buf_50
    assert "within limit" in msg_buf_50

    # Non-compliant: 100 MB (must be strictly < 100 MB)
    ok_buf_100, msg_buf_100 = verify_staging_buffer_size(100 * 1024 * 1024, max_mb=100.0)
    assert not ok_buf_100
    assert "exceeds maximum allowed limit" in msg_buf_100

    # Non-compliant: 150 MB
    ok_buf_150, msg_buf_150 = verify_staging_buffer_size(150 * 1024 * 1024, max_mb=100.0)
    assert not ok_buf_150
    assert "exceeds maximum allowed limit" in msg_buf_150

    # 4. Test integrated verification
    ok_full, msgs_full = verify_gcs_staging_config(
        STANDARD_GCS_LIFECYCLE_POLICY,
        buffer_bytes=10 * 1024 * 1024,
    )
    assert ok_full
    assert len(msgs_full) == 2

    # Integrated failure when buffer exceeds limit
    bad_full, msgs_bad = verify_gcs_staging_config(
        STANDARD_GCS_LIFECYCLE_POLICY,
        buffer_bytes=120 * 1024 * 1024,
    )
    assert not bad_full
