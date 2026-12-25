# Skill Evolution & CompiledTool Graduation (`iris evolve`)

Iris Agent goes beyond prose-only `SKILL.md` refinement with a 3-stage lifecycle (`harness/knowledge/evolve.py`):

1. **Draft:** Extracts recurring high-hit pitfalls into candidate `SKILL.md` playbooks.
2. **Prune:** Removes low-confidence stale memory records so context briefings stay lean.
3. **Graduate:** Compiles proven skills (`>= 3` verified successes) into zero-token deterministic `CompiledTool` Python modules with auto-generated pytest smoke tests.

```bash
iris evolve                                  # Run draft + prune
iris evolve --graduate my_workflow --successes 3
iris export-hermes --dest ~/.hermes/skills   # Export SKILL.md playbooks to Hermes format
```
