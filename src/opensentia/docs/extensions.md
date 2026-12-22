# Perception plugins and connections

[Index](INDEX.md)

[Perception plugins](interfaces.md#perception-plugins) can define sampling, transduction, processing, encoding or presets. [Observer.pipeline](observers.md#observerpipeline) builds a graph with explicit exports. Grouped images default to per-eye state. Joint nodes combine views. Processing and delivery delays accumulate along a chain. Merges require matching sample clocks.

CPU transforms use NumPy. GPU nodes implement WGSL. Native policy requires matching devices and mixed policy permits transfers. Compatible graphs execute across Batch rows. A [connector](interfaces.md#connector-plugins) consumes one authorized stream and world through a host subscription. Observation, inspection and interaction have separate permissions. Connector actions are requests to the host.

Discovery reads metadata. Loading a provider executes trusted code in process. [Plugin and connector commands](cli.md#plugins) expose installed providers.

## Connector

Host connector base class. Implement open, send and cleanup with declared privileges.

<!-- signature -->

```text
Connector()
```

[`connectors/connection.py`](../connectors/connection.py)

### `Connector.open`

<!-- signature -->

Acquire resources on the consumer thread.

```text
Connector.open(context)
```

### `Connector.send`

<!-- signature -->

Consume one permitted Packet on the worker thread. Exceptions mark the connection failed.

```text
Connector.send(packet)
```

### `Connector.close`

<!-- signature -->

Release resources on the consumer thread.

```text
Connector.close()
```

## connect

Bind a trusted connector to a mode, stream and source. Validate actual viewpoints and eye order.

<!-- signature -->

```text
connect(plugin, **options) -> Connection
```

[`connectors/connection.py`](../connectors/connection.py)

## RGBMailbox

Byte-limited handoff for display. Slow consumers may miss frames. Use a recording for full provenance.

<!-- signature -->

```text
RGBMailbox(*, max_bytes=134217728)
```

[`sensing/preview.py`](../sensing/preview.py)

### `RGBMailbox.offer`

<!-- signature -->

Never wait for a consumer, device readback, encoder or network.

```text
RGBMailbox.offer(frame)
```

### `RGBMailbox.take`

<!-- signature -->

Transfer the pending lease to the consumer, or return None.

```text
RGBMailbox.take()
```

### `RGBMailbox.close`

<!-- signature -->

Drop the pending lease. Previously taken frames remain valid.

```text
RGBMailbox.close()
```
