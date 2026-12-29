import torch
from meteomesh.evaluation.rollout import update_autoregressive_window
from meteomesh.lightning.deterministic_g3 import G3MetricAttentionWeatherLightning
from meteomesh.training.anchor_corrected_g3 import build_g3_lacr_model


def initialise(test_dm, static_path, train_cfg, checkpoints, DEVICE):
    horizon, backbone_tout = 40, 8

    def autocast_context():
        return torch.autocast("cuda", dtype=torch.bfloat16)

    def read_checkpoint(path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        raw = checkpoint.get("state_dict", checkpoint)
        state = {}
        for original, tensor in raw.items():
            key = str(original)
            while key.startswith("_orig_mod.") or key.startswith("module."):
                key = key.split(".", 1)[1]
            if key in state:
                raise ValueError(f"Duplicate checkpoint tensor after prefix cleanup: {key}")
            state[key] = tensor
        return state, dict(checkpoint.get("hyper_parameters", {}) or {})

    def strict_load(model, name):
        state, hparams = read_checkpoint(checkpoints[name])
        for field, expected in (
            ("C", test_dm.C),
            ("Tin", test_dm.Tin),
            ("N_mesh", test_dm.N_mesh),
            ("metric_node_dim", test_dm.metric_node_dim),
        ):
            if field in hparams and int(hparams[field]) != int(expected):
                raise ValueError(f"{name}: checkpoint {field}={hparams[field]}, expected {expected}.")
        expected_tout = backbone_tout if name == "deterministic" else horizon
        checkpoint_tout = hparams.get("Tout", hparams.get("target_horizon"))
        if checkpoint_tout is not None and int(checkpoint_tout) != expected_tout:
            raise ValueError(f"{name}: checkpoint horizon {checkpoint_tout}, expected {expected_tout}.")
        current = model.state_dict()
        graph_suffixes = (
            "edge_src_sorted",
            "edge_rowptr",
            "edge_degree",
            "edge_attr_sorted",
            "boundary_band_id",
            "band_slot",
        )
        for key, expected in current.items():
            if key.endswith(graph_suffixes):
                if key not in state or state[key].shape != expected.shape:
                    raise ValueError(f"{name}: missing or incompatible graph buffer {key}.")
                equal = torch.allclose(state[key].float(), expected.float(), rtol=1e-6, atol=1e-6)
                if not equal:
                    raise ValueError(f"{name}: graph buffer {key} differs from the current static graph.")
        model.load_state_dict(state, strict=True)
        model.eval()
        print(f"{name}: loaded {len(state)} tensors from {checkpoints[name]}")
        return model

    det_cfg = train_cfg["deterministic"]["model"]
    det_model = G3MetricAttentionWeatherLightning(
        C=int(test_dm.C),
        Tin=int(test_dm.Tin),
        Tout=backbone_tout,
        edge_index_base=test_dm.edge_index_base,
        edge_attr_base=test_dm.edge_attr_base,
        N_mesh=int(test_dm.N_mesh),
        metric_node_dim=int(test_dm.metric_node_dim),
        metric_edge_dim=int(det_cfg.get("metric_edge_dim", 6)),
        metric_edge_hidden_dim=int(det_cfg.get("metric_edge_hidden_dim", 32)),
        embed_dim=int(det_cfg.get("embed_dim", 128)),
        blocks=int(det_cfg.get("blocks", 4)),
        heads_v=int(det_cfg.get("heads_v", 4)),
        heads_xy=int(det_cfg.get("heads_xy", 4)),
        attn_drop_xy=float(det_cfg.get("attn_drop_xy", 0.0)),
        static_geo_ch=int(det_cfg.get("static_geo_ch", 4)),
        static_pos2d_ch=int(det_cfg.get("static_pos2d_ch", 4)),
    )
    det_model = strict_load(det_model, "deterministic")
    uniform_eval_weight = torch.ones(int(test_dm.N_mesh), dtype=torch.float32)
    a1_model = build_g3_lacr_model(train_cfg["a1"], test_dm, static_path, uniform_eval_weight)
    a1_model = strict_load(a1_model, "a1")
    a3_model = build_g3_lacr_model(train_cfg["a3"], test_dm, static_path, uniform_eval_weight)
    a3_model = strict_load(a3_model, "a3")
    a4_model = build_g3_lacr_model(train_cfg["a4"], test_dm, static_path, uniform_eval_weight)
    a4_model = strict_load(a4_model, "a4")

    det_state = det_model.net.state_dict()
    a1_backbone_state = a1_model.backbone.state_dict()
    if det_state.keys() != a1_backbone_state.keys():
        raise ValueError("The deterministic and A1 backbone state_dict keys differ.")
    for key in det_state:
        if not torch.equal(det_state[key].cpu(), a1_backbone_state[key].cpu()):
            raise ValueError(f"A1 backbone differs from the selected deterministic G3 checkpoint at {key}.")
    del det_model
    a1_model = a1_model.to(DEVICE).eval()
    a3_model = a3_model.to(DEVICE).eval()
    a4_model = a4_model.to(DEVICE).eval()
    print("Verified A1 frozen backbone equals deterministic G3 Tout=8 exactly.")
    print("A1 anchor steps:", [step + 1 for pair in a1_model.boundary_indices for step in pair])

    def prepare_batch(batch):
        inputs, target = batch
        if len(inputs) != 4:
            raise ValueError("G3 evaluation expects (x_all, geo, pos2d, metric_static).")
        return (
            tuple(value.to(DEVICE, non_blocking=True).float() for value in inputs),
            target.to(DEVICE, non_blocking=True).float()[:, :horizon],
        )

    @torch.inference_mode()
    def a1_anchors_and_first(inputs):
        with autocast_context():
            output = a1_model(inputs)
        return output["anchors"].detach(), output["y_backbone"].detach()

    @torch.inference_mode()
    def rollout_from_a1(inputs, first_chunk, anchors, alpha_node=None):
        x_all, geo, pos2d, metric_static = inputs
        state, chunks, completed, block_idx = x_all, [], 0, 0
        while completed < horizon:
            take = min(backbone_tout, horizon - completed)
            if block_idx == 0:
                chunk = first_chunk[:, :take]
            else:
                with autocast_context():
                    chunk = a1_model.backbone((state, geo, pos2d, metric_static))[:, :take]
            if alpha_node is not None and block_idx < anchors.size(1) and take >= a1_model.predict_window:
                width = int(a1_model.predict_window)
                raw = chunk[:, -width:]
                anchor = anchors[:, block_idx, -width:].to(dtype=chunk.dtype)
                alpha = alpha_node[block_idx, -width:].to(dtype=chunk.dtype).unsqueeze(0)
                chunk = chunk.clone()
                chunk[:, -width:] = raw + alpha * (anchor - raw)
            chunks.append(chunk)
            state = update_autoregressive_window(state, chunk)
            completed += int(chunk.size(1))
            block_idx += 1
        return torch.cat(chunks, dim=1)[:, :horizon]

    anchor_steps = [step + 1 for pair in a1_model.boundary_indices for step in pair]
    anchor_indices = torch.as_tensor([step - 1 for step in anchor_steps], device=DEVICE, dtype=torch.long)

    def boundary_pairs(sequence):
        return torch.stack([sequence[:, pair] for pair in a1_model.boundary_indices], dim=1)

    return a1_model, a3_model, a4_model, a1_anchors_and_first, rollout_from_a1
