## Summary

<!-- What changes, and why. -->

## Linked issue

<!-- e.g. "Closes #42" — or "none". -->

## Files touched

<!-- Every file this PR adds/changes/removes, one per line. Reviewers use this
     list to spot overlap with other in-flight PRs before merging. -->

-

## How each acceptance criterion was verified

<!-- Paste the actual command output. "Should work" is not verification.
     Before pasting Scout's output, remove listing names and listing ids, both
     Airbnb's `source_listing_id` and Scout's `id`: hosts write the names, some
     sign them with their own first name, Airbnb's id leads back to the
     listing, and Scout's comes close to the same lookup. See docs/DATA.md § 4. -->

## Checklist

- [ ] CI is green (`lint + types`, `unit tests`, `integration`)
- [ ] Self-review done (e.g. `/code-review`) and findings addressed
- [ ] New or changed behavior is covered by tests
- [ ] No silent `except`: every caught error is handled or re-raised with context
- [ ] No personal data stored or displayed (host/reviewer names and IDs), and no listing names or listing ids pasted into this PR — see `docs/DATA.md` § 4
- [ ] No Inside Airbnb data, derived data, or embeddings added to the repo
- [ ] No test calls the real Anthropic API
- [ ] Docs updated if behavior or design changed (`docs/*.md`, `CHANGELOG.md`)

## Follow-ups

<!-- Anything discovered but out of scope. The operator moves these into the
     backlog's Inbox. Propose IDs; the operator decides. -->
