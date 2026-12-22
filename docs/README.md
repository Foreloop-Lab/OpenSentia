# OpenSentia documentation

After [installation](INSTALL.md), [read the first pair](TUTORIALS.md#01-first-frame) or [compare two histories](EXAMPLES.md#same-now).

## Build an experiment

| Task | Guide |
| --- | --- |
| Geometry, appearance, contacts | [Worlds](ENVIRONMENT.md) · [Recipes](CONFIG.md) |
| Eyes, body, sensors, actions | [Observers](OBSERVERS.md) · [Tutorials](TUTORIALS.md) |
| Control availability | [Ports and clocks](REFERENCE.md) · [Recording](OBSERVATION.md) |
| Trace and compare inputs | [Examples](EXAMPLES.md) · [Contracts](ARCHITECTURE.md) · [Validation](VALIDATION.md) |
| Rendering and parallelism | [GPU](GPU.md) · [Reset](TUTORIALS.md#10-reset-one-row) |

## Connect research code

- **Models and controllers**. [From pixels to actions](MODELS.md) passes a delivered left image to a controller. DLPack consumers can share device data.
- **AI research assistants**. [CLI](CLI.md) preflight, execution and verification. See [recipe errors](CONFIG.md), [operator instructions](../src/opensentia/AGENT.md) and [automation](../tools/agent_example.py). Operators and agents receiving observations have different privileges.
- **Extensions**. [Perception plugins](PLUGINS.md) customize sampling and representations. [Connectors](CONNECTORS.md) forward selected deliveries to external devices.

## Reference and development

[Python API](API.md) · [CLI](CLI.md) · [Configuration](CONFIG.md) · [Contributing](CONTRIBUTING.md) · [Build and attribution](PROJECT.md) · [Changes](../CHANGELOG.md)

[Release checklist](RELEASE.md) · [Governance](../GOVERNANCE.md) · [Security](../SECURITY.md) · [Citation](../CITATION.cff)
