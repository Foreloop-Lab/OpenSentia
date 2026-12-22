# Local experiment operator

Use the installed opensentia CLI. Pass --json for one structured result on stdout. Keep help text for human readers. On failure read stderr and the exit status. Keep the CLI schema with each result.

1. Query `opensentia doctor --json` and `opensentia schema scene --json`. Package presence alone does not verify a device path.
2. Start in a new directory. Run `opensentia init flight --out flight.yaml --json`. Treat units literally. Keep the exact scene schema.
3. Run `opensentia validate flight.yaml --device cpu --json`. Inspect plans, resolved resources and clocks. Validation can open device contexts. It never samples. Supply trusted extensions only after explicit approval.
4. For an error inspect field, code, witness, remedy and retriable. Correct the input first. Never overwrite results. If a run failed after output creation, preserve it and use a new path.
5. Run `opensentia run flight.yaml --device cpu --frames 35 --out capture --json`. Compare plan_digest with the chosen observer's validated digest. The run includes tick zero and 35 world frame intervals.
6. Check `opensentia verify capture --json` against the run counts. Use `opensentia replay capture --end-tick 8800 --out pair.png --json` for actual received pixels. The four 48 kHz columns are exposure start, exposure end, processing completion and arrival. Application read time is separate.

An authorized host can inspect the recipe, plans and host files. Only grant the experimental agent its own Port and explicitly delivered channels. Keep snapshots, other rigs, pending results and privileged views out of agent inputs. Integrity checks cannot establish physical accuracy or learning.
