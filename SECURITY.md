# Security policy

## Report a vulnerability privately

Email **Mingyu Huang** at **bernard3378@gmail.com** with the subject `[OpenSentia security]`. Keep unpatched vulnerabilities out of public issues and pull requests.

Include the affected build, platform, trust boundary, impact and safe steps to reproduce. Use a small synthetic example when possible. Omit credentials, private recordings, sensitive snapshots and exploit code. If you need to share sensitive material, arrange a suitable channel first.

The maintainer will assess the scope, coordinate disclosure with the reporter where possible and document affected versions and mitigations. Maintenance targets the current alpha. There is no guaranteed response time or backport policy.

## Trust boundaries

- A `Port` exposes the signals delivered to one observer. In-process code can still access host resources. Load only trusted plugins and connectors. Run untrusted code in an appropriately isolated environment.
- Host diagnostics can reveal hidden state. Public examples may include clearly labeled diagnostics from shareable synthetic scenes. Review outputs for private data, paths and unpublished conditions before sharing. Keep host data separate from agent inputs.

For discrepancies without a security impact, follow the [scientific correction process](GOVERNANCE.md#scientific-corrections).
