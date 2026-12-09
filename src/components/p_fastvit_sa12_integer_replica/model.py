"""The fastvit_sa12 integer model of the Hailo-8 as an explicit PyTorch module.

replica.py interprets the graph of a capture; this file states the same network as code. Three levels:

    IntOp       one atomic op of intops.py with its configuration and its integer arrays
    Int<Layer>  one HN layer: a fixed sequence of atomic ops (convolution, conv&add, dense, matmul, ...)
    IntFastViT  the 95 layers arranged as stem, four stages and head, with an explicit forward

The module is built empty and filled by load_capture() from a capture (capture.py). Loading checks that every
layer of the capture is claimed by exactly one layer module of the same class and with the same op sequence, and
check_wiring() checks that the forward connects the layers as the HN does. Kernels and biases are integer
parameters (requires_grad False), every other array is a buffer; all of them are in the state_dict. Tensors are
int64, NHWC. The layout follows the DFC graph, where each reparameterized branch, folded batch norm and the
on-chip normalization is already one layer, so blocks correspond to the on-chip structure.

    model = IntFastViT().load_capture(capture_dir).to("cuda")
    integers = model(images)            # (N, 1, 1, 1000), the output of fc3
    logits = model.logits(integers)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

import intops

NETWORK = "fastvit_sa12"
PARAMETER_ARRAYS = ("kernel", "bias")


class IntOp(nn.Module):
    """One atomic op. `kind` is the acceleras class name; cfg and the arrays come from the capture."""

    def __init__(self, kind: str):
        super().__init__()
        if kind not in intops.OPS:
            raise ValueError(f"no integer implementation of {kind}")
        self.kind = kind
        self.cfg: dict | None = None
        self.array_names: list[str] = []

    def load(self, cfg: dict, arrays: dict[str, torch.Tensor]) -> None:
        if cfg["class"] != self.kind:
            raise ValueError(f"{cfg['name']}: the capture holds {cfg['class']}, the model expects {self.kind}")
        self.cfg = cfg
        self.array_names = sorted(arrays)
        for name in self.array_names:
            if name in PARAMETER_ARRAYS:
                setattr(self, name, nn.Parameter(arrays[name], requires_grad=False))
            else:
                self.register_buffer(name, arrays[name])

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        if self.cfg is None:
            raise RuntimeError("the op holds no capture; call IntFastViT.load_capture first")
        arrays = {name: getattr(self, name) for name in self.array_names}
        (output,) = intops.OPS[self.kind](self.cfg, arrays, list(inputs))
        return output


class IntLayer(nn.Module):
    """One HN layer. Subclasses give the acceleras layer class, the op sequence and the forward over the ops."""

    HAILO_CLASS: tuple[str, ...] = ()
    # (op name, acceleras op class, predecessors: op names or input indices)
    OPS: tuple[tuple[str, str, tuple], ...] = ()

    def __init__(self, name: str):
        super().__init__()
        self.hn_name = f"{NETWORK}/{name}"
        self.ops = nn.ModuleDict({op: IntOp(kind) for op, kind, _ in self.OPS})

    def load(self, record: dict, params) -> None:
        if record["class"] not in self.HAILO_CLASS:
            raise ValueError(f"{self.hn_name}: the capture holds {record['class']}, the model expects {self.HAILO_CLASS}")
        declared = [(op, kind, tuple(f"input_placeholder_{p}" if isinstance(p, int) else f"{self.hn_name}/{p}"
                                     for p in preds)) for op, kind, preds in self.OPS]
        captured = [(op["name"].rsplit("/", 1)[1], op["class"], tuple(op["preds"])) for op in record["ops"]]
        if declared != captured:
            raise ValueError(f"{self.hn_name}: op sequence differs\n  model   {declared}\n  capture {captured}")
        (last,) = record["flow_outputs"]["output_placeholder_0"]
        if last != f"{self.hn_name}/{self.OPS[-1][0]}":
            raise ValueError(f"{self.hn_name}: the capture takes the output from {last}")
        for op in record["ops"]:
            short = op["name"].rsplit("/", 1)[1]
            self.ops[short].load(op, intops.load_op_arrays(params, op["name"], "cpu"))

    def chain(self, x: torch.Tensor, *names: str) -> torch.Tensor:
        for name in names:
            x = self.ops[name](x)
        return x


class IntInput(IntLayer):
    HAILO_CLASS = ("HailoInputLayer",)
    OPS = (("output_op", "PassthruOp", (0,)),)

    def forward(self, images):
        return self.ops["output_op"](images.to(torch.int64))


class IntOutput(IntLayer):
    HAILO_CLASS = ("HailoOutputLayer",)
    OPS = (("input_op", "PassthruOp", (0,)),)

    def forward(self, x):
        return self.ops["input_op"](x)


class IntConv(IntLayer):
    """Convolution, bias, piecewise-linear activation. Also the layers DFC expresses as one: depthwise
    convolution, the input normalization and a standalone batch norm (both 1x1 depthwise)."""

    HAILO_CLASS = ("HailoConv",)
    OPS = (("conv_op", "ConvStrippedOp", (0,)), ("bias_add_op", "AddBiasOp", ("conv_op",)),
           ("act_op", "ActivationOp", ("bias_add_op",)), ("output_op", "PassthruOp", ("act_op",)))

    def forward(self, x):
        return self.chain(x, "conv_op", "bias_add_op", "act_op", "output_op")


class IntDepthwise(IntConv):
    HAILO_CLASS = ("HailoDepthwise",)


class IntNormalization(IntConv):
    HAILO_CLASS = ("HailoNormalization",)


class IntBatchNorm(IntConv):
    HAILO_CLASS = ("HailoBatchNorm",)


class IntConvAdd(IntLayer):
    """Convolution whose accumulator receives a second input before the bias: conv(x) + skip."""

    HAILO_CLASS = ("HailoConvAdd",)
    OPS = (("conv_op", "ConvStrippedOp", (0,)), ("elementwise_add_op", "ElementwiseAddOp", ("conv_op", 1)),
           ("bias_add_op", "AddBiasOp", ("elementwise_add_op",)), ("act_op", "ActivationOp", ("bias_add_op",)),
           ("output_op", "PassthruOp", ("act_op",)))

    def forward(self, x, skip):
        y = self.ops["elementwise_add_op"](self.ops["conv_op"](x), skip)
        return self.chain(y, "bias_add_op", "act_op", "output_op")


class IntDense(IntLayer):
    HAILO_CLASS = ("HailoDense",)
    OPS = (("flatten_op", "FlattenOp", (0,)), ("conv_op", "ConvStrippedOp", ("flatten_op",)),
           ("bias_add_op", "AddBiasOp", ("conv_op",)), ("act_op", "ActivationOp", ("bias_add_op",)),
           ("output_op", "PassthruOp", ("act_op",)))

    def forward(self, x):
        return self.chain(x, "flatten_op", "conv_op", "bias_add_op", "act_op", "output_op")


class IntAvgPool(IntLayer):
    HAILO_CLASS = ("HailoAvgPool",)
    OPS = (("avgpool_op", "AvgPoolOp", (0,)), ("bias_add_op", "AddBiasOp", ("avgpool_op",)),
           ("act_op", "ActivationOp", ("bias_add_op",)), ("passthru_op", "PassthruOp", ("act_op",)))

    def forward(self, x):
        return self.chain(x, "avgpool_op", "bias_add_op", "act_op", "passthru_op")


class IntMatmul(IntLayer):
    HAILO_CLASS = ("HailoMatmul",)
    OPS = (("matmul_op", "MatmulOp", (0, 1)), ("act_op", "ActivationOp", ("matmul_op",)),
           ("passthru_op", "PassthruOp", ("act_op",)))

    def forward(self, a, b):
        return self.chain(self.ops["matmul_op"](a, b), "act_op", "passthru_op")


class IntElementwiseAdd(IntLayer):
    HAILO_CLASS = ("HailoElementwiseAdd",)
    OPS = (("elementwise_add_op", "ElementwiseAddDirectOp", (0, 1)),
           ("bias_add_op", "AddBiasOp", ("elementwise_add_op",)), ("act_op", "ActivationOp", ("bias_add_op",)),
           ("passthru_op", "PassthruOp", ("act_op",)))

    def forward(self, a, b):
        return self.chain(self.ops["elementwise_add_op"](a, b), "bias_add_op", "act_op", "passthru_op")


class IntElementwiseSub(IntLayer):
    """a - b followed by an activation table (the exponential, inside the softmax)."""

    HAILO_CLASS = ("HailoElementwiseSub",)
    OPS = (("elementwise_sub_op", "ElementwiseSubDirectOp", (0, 1)),
           ("bias_add_op", "AddBiasOp", ("elementwise_sub_op",)), ("act_op", "ActivationOp", ("bias_add_op",)),
           ("passthru_op", "PassthruOp", ("act_op",)))

    def forward(self, a, b):
        return self.chain(self.ops["elementwise_sub_op"](a, b), "bias_add_op", "act_op", "passthru_op")


class IntElementwiseMult(IntLayer):
    HAILO_CLASS = ("HailoElementwiseMult",)
    OPS = (("conv_op_a", "MockConvOp", (0,)), ("bias_add_op_a", "AddBiasOp", ("conv_op_a",)),
           ("conv_op_b", "MockConvOp", (1,)), ("bias_add_op_b", "AddBiasOp", ("conv_op_b",)),
           ("elementwise_mult_op", "ElementwiseMultOp", ("bias_add_op_a", "bias_add_op_b")),
           ("act_op", "ActivationOp", ("elementwise_mult_op",)), ("passthru_op", "PassthruOp", ("act_op",)))

    def forward(self, a, b):
        a = self.chain(a, "conv_op_a", "bias_add_op_a")
        b = self.chain(b, "conv_op_b", "bias_add_op_b")
        return self.chain(self.ops["elementwise_mult_op"](a, b), "act_op", "passthru_op")


class IntReduceMax(IntLayer):
    HAILO_CLASS = ("HailoReduceMax",)
    OPS = (("reduce_max_op", "ReduceMaxOp", (0,)),)

    def forward(self, x):
        return self.ops["reduce_max_op"](x)


class IntReduceSum(IntLayer):
    """Sum followed by an activation table (the reciprocal, inside the softmax)."""

    HAILO_CLASS = ("HailoReduceSum",)
    OPS = (("reduce_sum_op", "ReduceSumOp", (0,)), ("bias_add_op", "AddBiasOp", ("reduce_sum_op",)),
           ("act_op", "ActivationOp", ("bias_add_op",)), ("passthru_op", "PassthruOp", ("act_op",)))

    def forward(self, x):
        return self.chain(x, "reduce_sum_op", "bias_add_op", "act_op", "passthru_op")


class IntFormatConversion(IntLayer):
    """Reshape between the feature map (H, W, C) and the token sequence (1, H*W, C)."""

    HAILO_CLASS = ("HailoFormatConversion",)
    OPS = (("format_conversion_op", "SpatialReshapeOp", (0,)),)

    def forward(self, x):
        return self.ops["format_conversion_op"](x)


class IntResize(IntLayer):
    HAILO_CLASS = ("HailoResizeNearestNeighbor",)
    OPS = (("resize_nearest_neighbor_op", "ResizeNearestNeighborOp", (0,)),)

    def forward(self, x):
        return self.ops["resize_nearest_neighbor_op"](x)


class Stem(nn.Module):
    """Three reparameterized MobileOne blocks: 3x3 stride 2, depthwise 3x3 stride 2, 1x1."""

    def __init__(self, conv_a: str, depthwise: str, conv_b: str):
        super().__init__()
        self.conv_a, self.depthwise, self.conv_b = IntConv(conv_a), IntDepthwise(depthwise), IntConv(conv_b)

    def forward(self, x):
        return self.conv_b(self.depthwise(self.conv_a(x)))


class ConvFFN(nn.Module):
    """7x7 depthwise convolution, 1x1 expansion with GELU, 1x1 projection added to the block input."""

    def __init__(self, depthwise: str, expand: str, project: str):
        super().__init__()
        self.depthwise, self.expand, self.project = IntDepthwise(depthwise), IntConv(expand), IntConvAdd(project)

    def forward(self, x):
        return self.project(self.expand(self.depthwise(x)), x)


class RepMixerBlock(nn.Module):
    """Token mixer (the reparameterized RepMixer, one depthwise 3x3) followed by the ConvFFN."""

    def __init__(self, mixer: str, depthwise: str, expand: str, project: str):
        super().__init__()
        self.mixer, self.ffn = IntDepthwise(mixer), ConvFFN(depthwise, expand, project)

    def forward(self, x):
        return self.ffn(self.mixer(x))


class PatchEmbed(nn.Module):
    """Downsampling between stages: grouped 7x7 stride 2, then 1x1."""

    def __init__(self, reduce: str, project: str):
        super().__init__()
        self.reduce, self.project = IntConv(reduce), IntConv(project)

    def forward(self, x):
        return self.project(self.reduce(x))


class Softmax(nn.Module):
    """exp(x - max x) / sum, over the last token axis of every head, in four integer layers."""

    def __init__(self, index: int):
        super().__init__()
        self.maximum = IntReduceMax(f"reduce_max_softmax{index}")
        self.exponential = IntElementwiseSub(f"ew_sub_softmax{index}")
        self.reciprocal_sum = IntReduceSum(f"reduce_sum_softmax{index}")
        self.normalize = IntElementwiseMult(f"ew_mult_softmax{index}")

    def forward(self, x):
        e = self.exponential(x, self.maximum(x))
        return self.normalize(self.reciprocal_sum(e), e)


class Attention(nn.Module):
    """Multi-head self-attention on the token sequence. DFC splits the qkv projection into three convolutions."""

    def __init__(self, index: int, to_tokens: str, scores: str, aggregate: str, project: str, to_map: str):
        super().__init__()
        self.to_tokens = IntFormatConversion(to_tokens)
        self.query = IntConv(f"conv_feature_splitter{index}_1")
        self.key = IntConv(f"conv_feature_splitter{index}_2")
        self.value = IntConv(f"conv_feature_splitter{index}_3")
        self.scores = IntMatmul(scores)
        self.softmax = Softmax(index)
        self.aggregate = IntMatmul(aggregate)
        self.project = IntConv(project)
        self.to_map = IntFormatConversion(to_map)

    def forward(self, x):
        tokens = self.to_tokens(x)
        weights = self.softmax(self.scores(self.query(tokens), self.key(tokens)))
        return self.to_map(self.project(self.aggregate(weights, self.value(tokens))))


class AttentionBlock(nn.Module):
    """x + attention(norm(x)), then the ConvFFN."""

    def __init__(self, norm: str, attention: Attention, add: str, depthwise: str, expand: str, project: str):
        super().__init__()
        self.norm, self.attention, self.add = IntBatchNorm(norm), attention, IntElementwiseAdd(add)
        self.ffn = ConvFFN(depthwise, expand, project)

    def forward(self, x):
        return self.ffn(self.add(x, self.attention(self.norm(x))))


class SqueezeExcite(nn.Module):
    """x * resize(fc2(fc1(avgpool(x)))): the channel gate of the last convolution."""

    def __init__(self, pool: str, reduce: str, expand: str, resize: str, scale: str):
        super().__init__()
        self.pool, self.reduce, self.expand = IntAvgPool(pool), IntDense(reduce), IntDense(expand)
        self.resize, self.scale = IntResize(resize), IntElementwiseMult(scale)

    def forward(self, x):
        return self.scale(x, self.resize(self.expand(self.reduce(self.pool(x)))))


class Head(nn.Module):
    """Grouped 3x3 expansion to 1024 channels, squeeze-excite, global average pool, classifier."""

    def __init__(self):
        super().__init__()
        self.expand = IntConv("conv37")
        self.gate = SqueezeExcite("avgpool1", "fc1", "fc2", "resize1", "ew_mult1")
        self.pool, self.classifier = IntAvgPool("avgpool2"), IntDense("fc3")

    def forward(self, x):
        return self.classifier(self.pool(self.gate(self.expand(x))))


def repmixer_stage(*blocks: tuple[str, str, str, str]) -> nn.Sequential:
    return nn.Sequential(*(RepMixerBlock(*names) for names in blocks))


class IntFastViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = IntInput("input_layer1")
        self.normalization = IntNormalization("normalization1")
        self.stem = Stem("conv1", "dw1", "conv2")
        # stage 1: 64 channels at 56x56
        self.stage1 = repmixer_stage(("dw2", "dw3", "conv3", "conv4"), ("dw4", "dw5", "conv5", "conv6"))
        self.embed2 = PatchEmbed("conv7", "conv8")
        # stage 2: 128 channels at 28x28
        self.stage2 = repmixer_stage(("dw6", "dw7", "conv9", "conv10"), ("dw8", "dw9", "conv11", "conv12"))
        self.embed3 = PatchEmbed("conv13", "conv14")
        # stage 3: 256 channels at 14x14
        self.stage3 = repmixer_stage(
            ("dw10", "dw11", "conv15", "conv16"), ("dw12", "dw13", "conv17", "conv18"),
            ("dw14", "dw15", "conv19", "conv20"), ("dw16", "dw17", "conv21", "conv22"),
            ("dw18", "dw19", "conv23", "conv24"), ("dw20", "dw21", "conv25", "conv26"))
        self.embed4 = PatchEmbed("conv27", "conv28")
        # stage 4: 512 channels at 7x7, a 7x7 depthwise positional encoding and two attention blocks
        self.position = IntDepthwise("dw22")
        self.stage4 = nn.Sequential(
            AttentionBlock("batch_norm1",
                           Attention(1, "format_conversion1", "matmul1", "matmul2", "conv30", "format_conversion2"),
                           "ew_add11", "dw23", "conv31", "conv32"),
            AttentionBlock("batch_norm2",
                           Attention(2, "format_conversion3", "matmul3", "matmul4", "conv34", "format_conversion4"),
                           "ew_add13", "dw24", "conv35", "conv36"))
        self.head = Head()
        self.output = IntOutput("output_layer1")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images: (N, 224, 224, 3) with values 0..255. Returns the integers of the classifier, (N, 1, 1, 1000)."""
        x = self.stem(self.normalization(self.input(images)))
        x = self.stage1(x)
        x = self.stage2(self.embed2(x))
        x = self.stage3(self.embed3(x))
        x = self.stage4(self.position(self.embed4(x)))
        return self.output(self.head(x))

    def logits(self, integers: torch.Tensor) -> torch.Tensor:
        op = self.output.ops["input_op"]
        return (integers.to(torch.float32) - op.f_output_zero_point.to(torch.float32)) * op.f_output_scale.to(torch.float32)

    def layers(self) -> dict[str, IntLayer]:
        found: dict[str, IntLayer] = {}
        for module in self.modules():
            if isinstance(module, IntLayer):
                if module.hn_name in found:
                    raise ValueError(f"{module.hn_name} appears twice in the model")
                found[module.hn_name] = module
        return found

    def load_capture(self, capture_dir: Path) -> "IntFastViT":
        """Fill every op from a capture. Fails unless the capture and the model hold the same set of layers."""
        capture_dir = Path(capture_dir)
        graph = json.loads((capture_dir / "graph.json").read_text())
        params = np.load(capture_dir / "params.npz")
        records = {record["name"]: record for record in graph["layers"]}
        layers = self.layers()
        if set(records) != set(layers):
            raise ValueError(f"layers only in the capture: {sorted(set(records) - set(layers))}; "
                             f"only in the model: {sorted(set(layers) - set(records))}")
        for name, layer in layers.items():
            layer.load(records[name], params)
        self.hn_inputs = {name: list(record["hn_inputs"]) for name, record in records.items()}
        return self

    def traced_forward(self, images: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, list[str]]]:
        """One forward that records every layer output and, per layer, the layers that produced its inputs."""
        outputs: dict[str, torch.Tensor] = {}
        producers: dict[int, str] = {}
        wiring: dict[str, list[str]] = {}

        def hook(module, args, output):
            if module.hn_name in wiring:
                raise RuntimeError(f"{module.hn_name} ran twice in one forward")
            missing = [i for i, x in enumerate(args) if id(x) not in producers and module is not self.input]
            if missing:
                raise RuntimeError(f"{module.hn_name}: input {missing} is not the output of a layer")
            wiring[module.hn_name] = [] if module is self.input else [producers[id(x)] for x in args]
            producers[id(output)] = module.hn_name
            outputs[module.hn_name] = output

        handles = [layer.register_forward_hook(hook) for layer in self.layers().values()]
        try:
            self(images)
        finally:
            for handle in handles:
                handle.remove()
        return outputs, wiring

    def check_wiring(self, wiring: dict[str, list[str]]) -> list[str]:
        """Differences between the connections of a traced forward and the HN of the loaded capture."""
        problems = [f"{name} did not run" for name in self.hn_inputs if name not in wiring]
        for name, inputs in wiring.items():
            if inputs != self.hn_inputs[name]:
                problems.append(f"{name}: the model feeds {inputs}, the HN feeds {self.hn_inputs[name]}")
        return problems

    def writeback_targets(self) -> dict[str, np.ndarray]:
        """Kernels and biases keyed as in params.npz, the --targets input of writeback.py."""
        targets = {}
        for name, layer in self.layers().items():
            for op_name, op in layer.ops.items():
                for array in PARAMETER_ARRAYS:
                    if array in op.array_names:
                        targets[f"{name}/{op_name}|{array}"] = getattr(op, array).detach().cpu().numpy()
        return targets
