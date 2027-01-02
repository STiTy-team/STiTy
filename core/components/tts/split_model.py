"""Cuts the voice model so that one step can be computed without its second half.

The shipped file computes every step twice, with and without text, and mixes the two. The cut file takes
both halves as one batch, so the last step can leave the second one out. usage: python -m core.components.tts.split_model
"""
from pathlib import Path

import numpy as np

from .supertonic import DEFAULT_SUPERTONIC_DIR, NO_TEXT, SHIPPED_STEP, SPLIT_STEP, VOCODER_NCHWC

P = "/vector_estimator/"
MASKER = "vector_estimator.tts.ttl.uncond_masker."
INPUTS = {
    P + "Tile_1_output_0": ("noisy", ["batch", 144, "length"]),
    P + "Tile_3_output_0": ("latent_mask", ["batch", 1, "length"]),
    P + "Tile_4_output_0": ("text_mask", ["batch", 1, "letters"]),
    P + "Tile_2_output_0": ("time", ["batch", 1, 1]),
    P + "Concat_5_output_0": ("text", ["batch", 256, "letters"]),
    P + "Concat_6_output_0": ("style_key", ["batch", 50, 256]),
    P + "Concat_7_output_0": ("style_value", ["batch", 50, 256]),
}
OUTPUT = P + "vector_field/proj_out/Mul_output_0"


def lift_conv1d_to_conv2d(model) -> int:
    """Lift 1-D Conv nodes to 2-D (H=1) so ONNX Runtime activates NCHWc vectorized kernels."""
    from onnx import helper, numpy_helper

    g = model.graph
    init_map = {t.name: t for t in g.initializer}
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=13)
    new_nodes = []
    converted = 0
    ax_name = "__stity_nchwc_axis_2"
    ax_added = False
    for idx, n in enumerate(g.node):
        if n.op_type == "Conv" and len(n.input) >= 2 and n.input[1] in init_map:
            ks = next((list(a.ints) for a in n.attribute if a.name == "kernel_shape"), None)
            w_arr = numpy_helper.to_array(init_map[n.input[1]])
            if w_arr.ndim == 3 and (ks is None or len(ks) == 1):
                if not ax_added and opset >= 13:
                    g.initializer.append(numpy_helper.from_array(np.array([2], dtype=np.int64), name=ax_name))
                    ax_added = True
                w2_name = f"{n.input[1]}__2d_{idx}"
                g.initializer.append(numpy_helper.from_array(w_arr[:, :, None, :], name=w2_name))
                x2_name = f"{n.input[0]}__2di_{idx}"
                y2_name = f"{n.output[0]}__2do_{idx}"
                if opset >= 13:
                    unsq = helper.make_node("Unsqueeze", [n.input[0], ax_name], [x2_name])
                    sq = helper.make_node("Squeeze", [y2_name, ax_name], [n.output[0]])
                else:
                    unsq = helper.make_node("Unsqueeze", [n.input[0]], [x2_name], axes=[2])
                    sq = helper.make_node("Squeeze", [y2_name], [n.output[0]], axes=[2])
                attrs = {}
                for a in n.attribute:
                    if a.name == "kernel_shape":
                        attrs["kernel_shape"] = [1, a.ints[0]]
                    elif a.name == "strides":
                        attrs["strides"] = [1, a.ints[0]]
                    elif a.name == "dilations":
                        attrs["dilations"] = [1, a.ints[0]]
                    elif a.name == "pads":
                        attrs["pads"] = [0, a.ints[0], 0, a.ints[1]]
                    elif a.name == "group":
                        attrs["group"] = a.i
                    elif a.name == "auto_pad":
                        attrs["auto_pad"] = a.s.decode() if isinstance(a.s, bytes) else a.s
                conv2 = helper.make_node("Conv", [x2_name, w2_name] + list(n.input[2:]), [y2_name], **attrs)
                new_nodes.extend([unsq, conv2, sq])
                converted += 1
                continue
        new_nodes.append(n)
    del g.node[:]
    g.node.extend(new_nodes)
    used_inputs = {inp for node in g.node for inp in node.input}
    kept_inits = [t for t in g.initializer if t.name in used_inputs]
    del g.initializer[:]
    g.initializer.extend(kept_inits)
    return converted


def split(model_dir: Path) -> None:
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(model_dir / SHIPPED_STEP))
    values = {i.name: i for i in model.graph.initializer}
    values |= {n.output[0]: n.attribute[0].t for n in model.graph.node if n.op_type == "Constant"}
    made_by = {output: node for node in model.graph.node for output in node.output}

    needed, waiting = set(), [OUTPUT]
    while waiting:
        name = waiting.pop()
        if name in INPUTS or name not in made_by or name in needed:
            continue
        needed.add(name)
        waiting += made_by[name].input
    nodes = [node for node in model.graph.node if needed & set(node.output)]

    names = {old: new for old, (new, _) in INPUTS.items()} | {OUTPUT: "direction"}
    for node in nodes:
        node.input[:] = [names.get(name, name) for name in node.input]
        node.output[:] = [names.get(name, name) for name in node.output]
    used = {name for node in nodes for name in node.input}

    def port(name: str, shape: list):
        return helper.make_tensor_value_info(name, onnx.TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        nodes,
        "voice_step",
        [port(name, shape) for name, shape in INPUTS.values()],
        [port("direction", ["batch", 144, "length"])],
        [i for i in model.graph.initializer if i.name in used],
    )
    cut = helper.make_model(graph, opset_imports=model.opset_import, ir_version=model.ir_version)
    lift_conv1d_to_conv2d(cut)

    def value(name: str, shape: tuple) -> np.ndarray:
        return numpy_helper.to_array(values[name]).reshape(shape)

    np.savez(
        model_dir / NO_TEXT,
        style_key=value(P + "Expand_output_0", (1, 50, 256)),
        no_style_key=value(MASKER + "style_key_special_token", (1, 50, 256)),
        no_style_value=value(MASKER + "style_value_special_token", (1, 50, 256)),
        no_text=value(MASKER + "text_special_token", (1, 256, 1)),
    )
    unfinished = model_dir / (SPLIT_STEP + ".part")
    onnx.save(cut, str(unfinished))
    unfinished.replace(model_dir / SPLIT_STEP)

    voc_src = model_dir / "onnx/vocoder.onnx"
    if voc_src.is_file():
        voc = onnx.load(str(voc_src))
        lift_conv1d_to_conv2d(voc)
        voc_part = model_dir / (VOCODER_NCHWC + ".part")
        onnx.save(voc, str(voc_part))
        voc_part.replace(model_dir / VOCODER_NCHWC)


if __name__ == "__main__":
    split(DEFAULT_SUPERTONIC_DIR)
    print(f"written: {DEFAULT_SUPERTONIC_DIR / SPLIT_STEP}")
