import os

import torch

from tools.utils.logging import get_logger


def _adapt_legacy_rdbaformer_keys(model, state_dict, logger=None, expand_all=False):
    """Map legacy single-layer RDBAFormer checkpoint keys to the new ModuleDict layout."""
    legacy_prefix = "encoder.rdbaformer."
    new_prefix = "encoder.rdbaformers."
    has_legacy = any(key.startswith(legacy_prefix) for key in state_dict)
    has_new = any(key.startswith(new_prefix) for key in state_dict)
    if not has_legacy or has_new:
        return state_dict

    model_keys = model.state_dict().keys()
    target_layers = sorted({
        key.split(".")[2]
        for key in model_keys
        if key.startswith(new_prefix)
    }, key=lambda x: int(x) if str(x).isdigit() else str(x))
    if not target_layers:
        return state_dict

    if expand_all:
        layers_to_fill = target_layers
    elif len(target_layers) == 1:
        layers_to_fill = target_layers
    else:
        return state_dict

    def remap_suffix(suffix):
        if suffix.startswith("patch_conv."):
            return "patch_convs.0." + suffix[len("patch_conv."):]
        return suffix

    adapted_state_dict = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(legacy_prefix)
    }
    remapped = 0
    for key, value in state_dict.items():
        if not key.startswith(legacy_prefix):
            continue
        suffix = remap_suffix(key[len(legacy_prefix):])
        for layer in layers_to_fill:
            adapted_state_dict[f"{new_prefix}{layer}.{suffix}"] = value
        remapped += 1

    if logger is not None and remapped:
        if len(layers_to_fill) == 1:
            logger.info(
                "mapped legacy rdbaformer checkpoint keys to encoder.rdbaformers.%s.*",
                layers_to_fill[0],
            )
        else:
            logger.info(
                "broadcast legacy rdbaformer checkpoint keys to encoder.rdbaformers.%s",
                ",".join(layers_to_fill),
            )
    return adapted_state_dict


def _adapt_stage1_rctc_to_gtc_keys(model, state_dict, logger=None):
    """Map stage-1 RCTC decoder weights to stage-2 GTC+RCTC decoder layout."""
    model_keys = set(model.state_dict().keys())
    has_stage2_ctc = any(key.startswith("decoder.ctc_decoder.") for key in model_keys)
    has_nested_ctc = any(key.startswith("decoder.ctc_decoder.") for key in state_dict)
    has_flat_decoder = any(
        key.startswith("decoder.") and not key.startswith("decoder.gtc_decoder.")
        and not key.startswith("decoder.ctc_decoder.") for key in state_dict)

    if not has_stage2_ctc or has_nested_ctc or not has_flat_decoder:
        return state_dict

    adapted_state_dict = dict(state_dict)
    remapped = 0
    for key, value in state_dict.items():
        if not key.startswith("decoder."):
            continue
        if key.startswith("decoder.gtc_decoder.") or key.startswith("decoder.ctc_decoder."):
            continue
        new_key = "decoder.ctc_decoder." + key[len("decoder."):]
        if new_key in model_keys and new_key not in adapted_state_dict:
            adapted_state_dict[new_key] = value
            remapped += 1

    if logger is not None and remapped:
        logger.info(
            "mapped %d stage-1 decoder keys to decoder.ctc_decoder.* for stage-2 finetuning",
            remapped,
        )
    return adapted_state_dict

def save_ckpt(
    model,
    cfg,
    optimizer,
    lr_scheduler,
    epoch,
    global_step,
    metrics,
    is_best=False,
    logger=None,
    prefix=None,
):
    """
    Saving checkpoints

    :param epoch: current epoch number
    :param log: logging information of the epoch
    :param save_best: if True, rename the saved checkpoint to 'model_best.pth.tar'
    """
    if logger is None:
        logger = get_logger()
    if prefix is None:
        if is_best:
            save_path = os.path.join(cfg["Global"]["output_dir"], "best.pth")
        else:
            save_path = os.path.join(cfg["Global"]["output_dir"], "latest.pth")
    else:
        save_path = os.path.join(cfg["Global"]["output_dir"], prefix + ".pth")
    state_dict = model.module.state_dict() if cfg["Global"]["distributed"] else model.state_dict()
    state = {
        "epoch": epoch,
        "global_step": global_step,
        "state_dict": state_dict,
        "optimizer": None if is_best else optimizer.state_dict(),
        "scheduler": None if is_best else lr_scheduler.state_dict(),
        "config": cfg,
        "metrics": metrics,
    }
    torch.save(state, save_path)
    logger.info(f"save ckpt to {save_path}")


def load_ckpt(model, cfg, optimizer=None, lr_scheduler=None, logger=None):
    """
    Resume from saved checkpoints
    :param checkpoint_path: Checkpoint path to be resumed
    """
    if logger is None:
        logger = get_logger()
    checkpoints = cfg["Global"].get("checkpoints")
    pretrained_model = cfg["Global"].get("pretrained_model")

    status = {}
    if checkpoints and os.path.exists(checkpoints):
        checkpoint = torch.load(checkpoints, map_location=torch.device("cpu"))
        checkpoint["state_dict"] = _adapt_legacy_rdbaformer_keys(
            model, checkpoint["state_dict"], logger=logger, expand_all=False)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if lr_scheduler is not None:
            lr_scheduler.load_state_dict(checkpoint["scheduler"])
        logger.info(f"resume from checkpoint {checkpoints} (epoch {checkpoint['epoch']})")

        status["global_step"] = checkpoint["global_step"]
        status["epoch"] = checkpoint["epoch"] + 1
        status["metrics"] = checkpoint["metrics"]
    elif pretrained_model:
        if os.path.exists(pretrained_model):
            load_pretrained_params(model, pretrained_model, logger)
            logger.info(f"finetune from checkpoint {pretrained_model}")
        else:
            logger.warning(
                f"pretrained_model is set but not found: {pretrained_model}; train from scratch"
            )
    else:
        logger.info("train from scratch")
    return status


def load_pretrained_params(model, pretrained_model, logger):
    if pretrained_model.endswith(".safetensors"):
        from safetensors.torch import load_file
        logger.info(f"Loading weights from safetensors: {pretrained_model}")
        checkpoint = load_file(pretrained_model)
    else:
        logger.info(f"Loading weights using torch.load: {pretrained_model}")
        checkpoint = torch.load(pretrained_model, map_location=torch.device("cpu"))

    if "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    state_dict = _adapt_legacy_rdbaformer_keys(
        model, state_dict, logger=logger, expand_all=True)
    state_dict = _adapt_stage1_rctc_to_gtc_keys(
        model, state_dict, logger=logger)

    model.load_state_dict(state_dict, strict=False)
    model_keys = model.state_dict().keys()
    for name in model_keys:
        if name not in state_dict:
            logger.info(f"{name} is not in pretrained model")
