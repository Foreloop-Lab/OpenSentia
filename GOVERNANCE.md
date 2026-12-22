# Governance and roadmap

OpenSentia is founder-led and open to [contributions](CONTRIBUTING.md). Mingyu Huang makes final technical, merge and release decisions based on reproducible evidence, impact on research and maintenance cost. We record significant tradeoffs in issues or pull requests. Anyone can request reconsideration with new evidence.

Commercial use of the software is permitted under [Apache-2.0](LICENSE). Foreloop Lab owns and manages the [brand and logos](docs/PROJECT.md).

## Scientific corrections

1. **Report.** Share the smallest reproducible scene, exact build, device, clocks and actions. Identify the expected behavior and the first affected signal. Separate measurements from interpretations. Use [private reporting](SECURITY.md) if disclosure poses a security risk.
2. **Assess.** The maintainer checks the result independently, identifies affected builds and conditions, and states what remains uncertain. Flag risks to existing results and available workarounds as soon as they are known.
3. **Correct.** Add a regression test. Record affected versions, triggers, signals, potential impact, fixed build and any workaround in the [changelog](CHANGELOG.md). Explain when to rerun, reprocess or retain results. Preserve the original evidence. Researchers assess the impact on their conclusions.

## Alpha priorities

- Make first experiments easy to reproduce from an installed wheel.
- Keep sensor timing, permissions and recovery consistent across single and batched worlds.
- Validate native Linux execution on real hardware and document device limits.

Alpha APIs and file formats may change. Pin the exact build, archive recordings and check the changelog before upgrading. Published artifacts are immutable. These priorities carry no release dates or long-term compatibility commitments.
