# Example: Fixing a Production Bug

This example demonstrates the recommended workflow for diagnosing and fixing a bug without introducing regressions.

---

# Scenario

Moderation alerts stop appearing after several minutes of continuous audio streaming.

---

# Step 1 — Reproduce the Issue

Gather:

- Steps to reproduce
- Logs
- Error messages
- Browser console output
- Backend logs

Confirm the bug before making changes.

---

# Step 2 — Identify the Root Cause

Investigate:

- WebSocket connection state
- Session lifecycle
- Backend logs
- Streaming pipeline

Determine the actual cause instead of applying temporary fixes.

---

# Step 3 — Implement the Fix

Modify only the affected components.

Avoid unrelated refactoring.

Keep the change as small as possible.

---

# Step 4 — Test the Fix

Verify:

- Original bug is resolved
- Existing functionality still works
- Multiple sessions
- Long-running connections

Add regression tests where appropriate.

---

# Step 5 — Review

Ensure:

- No new warnings
- No performance degradation
- No duplicate logic
- Documentation updated if behavior changed

---

# Step 6 — Create Pull Request

Summarize:

- Root cause
- Solution
- Testing performed
- Risks
- Follow-up work

---

# Lessons Learned

Every production bug should improve the project.

Possible outcomes:

- Better logging
- Better monitoring
- Improved tests
- Stronger documentation

Document recurring issues to help future contributors.

---

# Success Criteria

A successful bug fix:

- Resolves the root cause
- Avoids regressions
- Includes appropriate tests
- Improves maintainability