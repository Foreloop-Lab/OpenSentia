"""Batch a trusted element function over world and view rows without exposing handles."""

import numpy as np

from ..devices import DeviceArray, context, pick, upload
from ..errors import SentiaError
from ..storage import sha
from .api import WGSL, check


def _read(buffer, dtype, offset):
    if dtype == "float32":
        return f"bitcast<f32>({buffer}[{offset}])"
    return f"(({buffer}[({offset})/4u]>>(8u*(({offset})%4u)))&255u)"


def _program(inputs, output, program, stateful):
    # All bindings are owned by the host. Indices passed to plugins are local to a row.
    declarations = []
    functions = []
    guards = []

    def binding(name, mode="read", kind="u32"):
        declarations.append(
            f"@group(0) @binding({len(declarations)}) var<storage,{mode}> {name}:array<{kind}>;"
        )
        guards.append(f"arrayLength(&{name})==0u")

    binding("metadata")
    binding("constants_table", kind="f32")
    binding("invalid", "read_write", "atomic<u32>")
    for j, layout in enumerate(inputs):
        name = f"data{j}"
        binding(name)
        dtype = "f32" if layout.dtype == "float32" else "u32"
        functions.append(f"""
fn input{j}(i:u32)->{dtype}{{
    if i>={layout.size}u{{ atomicStore(&invalid[0],1u); return {dtype}(0); }}
    let k=lane*{layout.size}u+i;
    return {_read(name, layout.dtype, "k")};
}}""")
    if stateful:
        binding("prior")
        functions.append(f"""
fn previous(i:u32)->f32{{
    if i>={output.size}u{{atomicStore(&invalid[0],1u);return 0.;}}
    if !has_previous(){{return 0.;}}
    return bitcast<f32>(prior[lane*{output.size}u+i]);
}}""")
    binding("result", "read_write")
    before = "prior[j]" if stateful else "0u"
    if output.dtype == "float32":
        test = "(bitcast<u32>(v)&0x7f800000u)==0x7f800000u"
        if output.bounds:
            a, b = map(float, output.bounds)
            test += f" || v < {a} || v > {b}"
        body = f"""
    let j=word;
    lane=j/{output.size}u;
    if !enabled(){{result[j]={before};return;}}
    let v:f32=evaluate(j%{output.size}u);
    if {test}{{atomicStore(&invalid[0],1u);}}
    result[j]=bitcast<u32>(v);
"""
    else:
        a, b = map(int, output.bounds)
        body = f"""
    var packed=0u;
    for(var k=0u;k<4u;k++){{
        let j=word*4u+k;
        lane=j/{output.size}u;
        if lane>=arrayLength(&metadata)/5u || !enabled(){{continue;}}
        let v:u32=evaluate(j%{output.size}u);
        if v<{a}u || v>{b}u{{atomicStore(&invalid[0],1u);}}
        packed|=v<<(8u*k);
    }}
    result[word]=packed;
"""
    return (
        "\n".join(declarations + functions)
        + """
var<private> lane:u32;
fn tick()->u32{return metadata[5u*lane];}
fn tick_high()->u32{return metadata[5u*lane+1u];}
fn sample_seed()->u32{return metadata[5u*lane+2u];}
fn enabled()->bool{return metadata[5u*lane+3u]!=0u;}
fn has_previous()->bool{return metadata[5u*lane+4u]!=0u;}
fn parameter(i:u32)->f32{
    if i>=arrayLength(&constants_table){atomicStore(&invalid[0],1u);return 0.;}
    return constants_table[i];
}
"""
        + program.source
        + f"""
@compute @workgroup_size(128)
fn process_rows(@builtin(global_invocation_id) gid:vec3u){{
    let word=gid.x+gid.y*131072u;
    if word>=arrayLength(&result) || {" || ".join(guards)}{{return;}}
    {body}
}}
"""
    )


class Kernel:
    def __init__(self, inputs, layout, program, worlds, views, stateful, shared):
        from ..version import native_module

        check(
            isinstance(program, WGSL) and len(inputs) <= 3,
            "Provide WGSL and at most three inputs per device node.",
        )
        check(not stateful or layout.dtype == "float32", "Stateful WGSL requires a float32 output.")
        self.layout = layout
        self.views = views
        self.worlds = worlds
        self.shared = shared
        self.shape = (worlds, views, *layout.shape)
        self.size = worlds * views * layout.size
        self.words = self.size if layout.dtype == "float32" else (self.size + 3) // 4
        check(
            self.words * 4 <= context().image_limits()[2], "Reduce the plugin output or batch size."
        )
        constants = np.asarray(program.constants, "f4").reshape(-1)
        check(np.isfinite(constants).all(), "Use finite shader constants.")
        self.constants = upload(constants if len(constants) else np.zeros(1, "f4"))
        code = _program(inputs, layout, program, stateful)
        self.digest = sha(code.encode() + constants.tobytes())
        try:
            self.program = native_module().Kernel(context(), code, "process_rows")
        except RuntimeError as exc:
            raise SentiaError(
                "PLUGIN_SHADER", "wgsl", "Correct the WGSL function.", reason=str(exc)
            ) from exc
        self.valid = np.zeros(worlds, bool)
        self.prior = None
        self.stateful = stateful

    def run(self, values, ticks, seeds, mask, flag):
        header = np.empty((self.worlds, self.views, 5), "u4")
        header[:, :, 0] = ticks[:, None]
        header[:, :, 1] = (ticks >> 32)[:, None]
        header[:, :, 2] = seeds
        header[:, :, 3] = mask[:, None]
        header[:, :, 4] = self.valid[:, None]
        buffers = [upload(header), self.constants, flag, *values]
        if self.stateful:
            if self.prior is None:
                self.prior = upload(np.zeros(self.shape, "f4"))
            buffers.append(self.prior)
        out = DeviceArray(self.shape, self.layout.dtype, shared=self.shared)
        buffers.append(out)
        groups = (self.words + 127) // 128
        self.program.run(
            [b.buffer for b in buffers], (min(1024, groups), (groups + 1023) // 1024, 1)
        )
        if self.stateful:
            self.valid |= mask
            self.prior = pick(out, list(range(self.worlds))) if self.shared else out
        return out

    def replace(self, ids, source):
        self.valid[ids] = False if source is None else self.valid[source]
        if source is not None and self.prior is not None:
            self.prior = pick(self.prior, [source if i in ids else i for i in range(self.worlds)])
