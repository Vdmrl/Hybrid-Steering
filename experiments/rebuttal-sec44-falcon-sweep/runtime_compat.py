"""Peer-compatible single-token norm shape repair, no intervention changes."""


def restore_sequence_axis(_module, inputs, output):
    if inputs[0].ndim == 3 and inputs[0].shape[1] == 1 and output.ndim == 2:
        return output.unsqueeze(1)
    return output


def install_falcon_norm_fix(model):
    count = 0
    for module in model.modules():
        if getattr(module, "mamba_rms_norm", False) and not getattr(
            module, "_hybrid_norm_hook", False
        ):
            module.norm.register_forward_hook(restore_sequence_axis)
            module._hybrid_norm_hook = True
            count += 1
    return count


def install_falcon_memory_fix(model):
    import ast
    import hashlib
    import inspect
    import textwrap
    import types

    from transformers.models.falcon_h1 import modeling_falcon_h1 as module

    source = textwrap.dedent(inspect.getsource(module.FalconH1Mixer.torch_forward))
    original_source = source
    formula_replacements = [
        (
            "G_intermediate = C[:, :, :, None, :, :] * B[:, :, None, :, :, :]  # shape: (b, c, l, s, h, n)\n        G = G_intermediate.sum(dim=-1)  # shape: (b, c, l, s, h)",
            "G = torch.einsum('bclhn,bcshn->bclsh', C, B)",
        ),
        (
            "Y_diag = (M[..., None] * hidden_states[:, :, None]).sum(dim=3)",
            "Y_diag = torch.einsum('bclsh,bcshp->bclhp', M, hidden_states)",
        ),
        (
            "states = (B_decay[..., None, :] * hidden_states[..., None]).sum(dim=2)",
            "states = torch.einsum('bclhn,bclhp->bchpn', B_decay, hidden_states)",
        ),
        (
            "new_states = (decay_chunk[..., None, None] * states[:, :, None, ...]).sum(dim=1)",
            "new_states = torch.einsum('bcsh,bchpn->bshpn', decay_chunk, states)",
        ),
    ]
    for old, new in formula_replacements:
        assert source.count(old) == 1, "unexpected installed formula; refuse contraction"
        source = source.replace(old, new)
    tree = ast.parse(source)

    class Fuse(ast.NodeTransformer):
        multiply = 0
        reduce = 0

        def visit_Assign(self, node):
            if any(isinstance(x, ast.Name) and x.id == "C_times_states" for x in node.targets):
                assert isinstance(node.value, ast.BinOp) and isinstance(node.value.op, ast.Mult)
                node.value = ast.parse(
                    "torch.einsum('bclhn,bchpn->bclhp', C.float(), states.float())", mode="eval"
                ).body
                self.multiply += 1
            return self.generic_visit(node)

        def visit_Call(self, node):
            f = node.func
            if (
                isinstance(f, ast.Attribute)
                and isinstance(f.value, ast.Name)
                and f.value.id == "C_times_states"
                and f.attr == "sum"
            ):
                assert (len(node.args) == 1 and ast.unparse(node.args[0]) == "-1") or any(
                    k.arg == "dim" and ast.unparse(k.value) == "-1" for k in node.keywords
                )
                self.reduce += 1
                return ast.copy_location(ast.Name(id="C_times_states", ctx=ast.Load()), node)
            return self.generic_visit(node)

    fuse = Fuse()
    tree = fuse.visit(tree)
    assert fuse.multiply == fuse.reduce == 1, "unexpected installed Mamba formula; refuse patch"
    ast.fix_missing_locations(tree)
    ns = dict(vars(module))
    exec(compile(tree, "<falcon-model-local-fused-contraction>", "exec"), ns)
    count = 0
    for mixer in model.modules():
        if isinstance(mixer, module.FalconH1Mixer):
            mixer.torch_forward = types.MethodType(ns["torch_forward"], mixer)
            count += 1
    return {
        "layers": count,
        "original_formula_sha256": hashlib.sha256(original_source.encode()).hexdigest(),
        "patched_formula_sha256": hashlib.sha256(ast.unparse(tree).encode()).hexdigest(),
        "operation": "five FP32 multiply-reductions fused into einsum; no weight changes",
    }
