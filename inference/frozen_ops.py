"""Inference operators copied verbatim from the scored implementation."""
import json
from collections import defaultdict
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image

HEIGHT = 40
WIDTH = 40
MERGE = 2
DIM = 1024
BLOCKS = (5, 23)
FLOOR = 0.01
CAP = 100
TILES = [(0, 0, 256, 256), (192, 0, 448, 256), (384, 0, 640, 256), (0, 192, 256, 448), (192, 192, 448, 448), (384, 192, 640, 448), (0, 384, 256, 640), (192, 384, 448, 640), (384, 384, 640, 640)]
WINDOW = 256
NATIVE = 640
WINDOW_THRESHOLD = 0.5
FINE = ('max', 'avg', 'max_fusion', 'dense', 'boundary')

def to_grid(tokens, batch, height=HEIGHT, width=WIDTH):
    """Undo Qwen's contiguous 2x2 merge-block ordering and return B,C,H,W."""
    if tokens.ndim != 2 or tokens.shape[0] != batch * height * width:
        raise ValueError(f"Unexpected token shape {tokens.shape}")
    return tokens.reshape(batch, height//MERGE, width//MERGE, MERGE, MERGE, -1).permute(
        0, 5, 1, 3, 2, 4).reshape(batch, -1, height, width)


def encode_inputs(processor, images):
    inputs = processor(images=images, return_tensors="pt", do_resize=False)
    shape = inputs["image_grid_thw"]
    if shape.tolist() != [[1, HEIGHT, WIDTH]] * len(images):
        raise ValueError(f"Unexpected image grid {shape.tolist()}")
    return inputs.pixel_values.to("cuda", dtype=torch.bfloat16), shape.to("cuda")


def load_vision(model_dir):
    from safetensors import safe_open
    from transformers import AutoConfig, AutoProcessor
    from transformers.modeling_utils import no_init_weights
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

    config = AutoConfig.from_pretrained(model_dir, local_files_only=True).vision_config
    if (config.patch_size, config.temporal_patch_size, config.spatial_merge_size,
            config.depth, config.hidden_size) != (16, 2, 2, 24, DIM):
        raise ValueError("Unexpected Qwen3-VL-4B visual architecture")
    config._attn_implementation = "sdpa"
    processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True).image_processor
    with no_init_weights():
        model = Qwen3VLVisionModel(config)
    by_shard = defaultdict(list)
    weights = json.loads((model_dir / "model.safetensors.index.json").read_bytes())["weight_map"]
    prefix = "model.visual."
    for name, shard in weights.items():
        if name.startswith(prefix):
            by_shard[shard].append(name)
    state = {}
    for shard, names in by_shard.items():
        with safe_open(model_dir / shard, framework="pt", device="cpu") as archive:
            state.update({k[len(prefix):]: archive.get_tensor(k) for k in names})
    if not state or {t.dtype for t in state.values()} != {torch.bfloat16}:
        raise ValueError("Unexpected dtype or missing vision tower")
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False).eval().to("cuda")
    return processor, model


def blend_weight(device):
    # A strictly positive weight at tile edges also preserves board-boundary coverage.
    phase = torch.arange(WINDOW, device=device, dtype=torch.float32) + .5
    ramp = 1 - (2 * phase / WINDOW - 1).abs()
    return (.125 + .875 * ramp)[:, None] * (.125 + .875 * ramp)[None, :]


def fuse_probabilities(joint, selection, weight):
    """Blend class-joint probabilities, P(fg)*P(class|fg), in board coordinates."""
    if joint.shape != (len(selection), 6, WINDOW, WINDOW) or len(set(selection)) != len(selection):
        raise ValueError("Tile count/shape or tile indices are inconsistent")
    board = joint.new_zeros((6, NATIVE, NATIVE))
    total = joint.new_zeros((NATIVE, NATIVE))
    for local, index in enumerate(selection):
        x, y, right, bottom = TILES[index]
        board[:, y:bottom, x:right].add_(joint[local] * weight)
        total[y:bottom, x:right].add_(weight)
    return board / total.clamp_min(torch.finfo(joint.dtype).tiny)


def components(joint, floor=FLOOR, cap=CAP):
    """Recover one ranked collection after fusion; uncovered pixels have zero joint mass."""
    joint = joint.detach().float().cpu().numpy()
    if not np.isfinite(joint).all():
        raise ValueError("Nonfinite fused probability")
    foreground = joint.sum(axis=0) > .5
    assigned = joint.argmax(axis=0)
    candidates, component_ids = [], {}
    for c, probabilities in enumerate(joint):
        plane = foreground & (assigned == c)
        if not plane.any():
            continue
        count, ids, stats, _ = cv2.connectedComponentsWithStats(plane.astype(np.uint8), connectivity=8)
        sums = np.bincount(ids.ravel(), weights=probabilities.ravel(), minlength=count)
        scores = sums[1:] / stats[1:, cv2.CC_STAT_AREA]
        for i in np.flatnonzero(scores >= floor):
            x, y, w, h = stats[i + 1, :4].tolist()
            candidates.append((float(scores[i]), c+1, i+1, [x,y,x+w,y+h]))
        component_ids[c+1] = ids
    candidates.sort(key=lambda row: -row[0])
    return [{"score": score, "label": c, "box": box, "mask": torch.from_numpy(component_ids[c] == i)}
            for score, c, i, box in candidates[:cap]]


def window_evidence(logits):
    """Use the same six foreground mask logits for window selection and conditioning."""
    if logits.ndim != 4 or logits.shape[1:] != (6, NATIVE, NATIVE):
        raise ValueError("Expected six full-resolution board logits")
    logits = logits.float()
    pooled = F.max_pool2d(logits, 8, stride=8)
    maps, scores = [], []
    for x, y, right, bottom in TILES:
        crop = logits[:, :, y:bottom, x:right]
        four = crop.flatten(2).topk(4, dim=2, sorted=False).values
        scores.append(four.sigmoid().mean(2).amax(1))
        maps.append(pooled[:, :, y//8:bottom//8, x//8:right//8])
    return torch.stack(scores, dim=1), torch.stack(maps, dim=1)


@torch.inference_mode()
def encode_grid(processor, tower, images):
    """Keep the official pre-merge activations on the same device as the pixel decoder."""
    activations = {}
    def capture(block):
        def hook(_module, _inputs, output):
            activations[block] = output
        return hook
    hooks = [tower.blocks[b].register_forward_hook(capture(b)) for b in BLOCKS]
    try:
        pixels, geometry = encode_inputs(processor, images)
        tower(pixels, geometry)
        return torch.cat([to_grid(activations[b], len(images)) for b in BLOCKS], dim=1).to(
            dtype=torch.float32, memory_format=torch.channels_last)
    finally:
        for hook in hooks:
            hook.remove()


def predict_tiles(decoder, features, maps):
    foreground, categories, _ = decoder(features, maps)
    joint = foreground.amax(1, keepdim=True).sigmoid() * categories.softmax(1)
    return F.interpolate(joint, size=(WINDOW, WINDOW), mode="bilinear", align_corners=False, antialias=True)


class WindowSegmenter(nn.Module):
    """A single Qwen tower and one foreground decoder instance at both scales."""
    def __init__(self, tower, processor, decoder, tile_batch=4):
        super().__init__()
        if tile_batch < 1:
            raise ValueError("tile_batch must be positive")
        self.tower, self.processor, self.decoder = tower, processor, decoder
        self.tile_batch = tile_batch
        self.register_buffer("blend", blend_weight(next(decoder.parameters()).device), persistent=False)

    def route(self, grid):
        return window_evidence(self.decoder.foreground(grid))

    def encode_tiles(self, gray, indices):
        views = [gray.crop(TILES[i]).resize((NATIVE, NATIVE), Image.Resampling.BILINEAR).convert("RGB")
                 for i in indices]
        return encode_grid(self.processor, self.tower, views)

    @torch.inference_mode()
    def forward(self, image):
        if image.size != (NATIVE, NATIVE):
            raise ValueError("Expected one 640 x 640 DeepPCB image")
        gray = image.convert("L")
        grid = encode_grid(self.processor, self.tower, [gray.convert("RGB")])
        scores, maps = self.route(grid)
        kept = (scores[0] >= WINDOW_THRESHOLD).nonzero().flatten().tolist()
        tiles = []
        for begin in range(0, len(kept), self.tile_batch):
            batch = kept[begin:begin+self.tile_batch]
            tiles.append(predict_tiles(self.decoder, self.encode_tiles(gray, batch), maps[0, batch]))
        joint = (fuse_probabilities(torch.cat(tiles), kept, self.blend) if kept
                 else self.blend.new_zeros((6, NATIVE, NATIVE)))
        return joint, kept, scores[0]


class QwenMaskHead(nn.Module):
    def __init__(self, layer_width=1024):
        super().__init__()
        self.width = layer_width
        self.layer_norms = nn.ModuleList([nn.LayerNorm(layer_width), nn.LayerNorm(layer_width)])
        self.project = nn.Sequential(
            nn.Conv2d(2 * layer_width, 128, 1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(a, 4*b, 3, padding=1, bias=False), nn.PixelShuffle(2),
                          nn.BatchNorm2d(b), nn.ReLU(inplace=True))
            for a, b in ((128, 96), (96, 48), (48, 24), (24, 12))
        ])
        self.class_logits = nn.Conv2d(12, 6, 1)

    def forward(self, features):
        if features.ndim != 4 or features.shape[1] != 2 * self.width:
            raise ValueError("Expected two row-major Qwen vision feature maps concatenated in channels")
        layers = features.split(self.width, dim=1)
        normalized = [norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
                      for norm, x in zip(self.layer_norms, layers, strict=True)]
        return self.class_logits(self.decoder(self.project(torch.cat(normalized, dim=1))))


class SemanticHead(nn.Module):
    def __init__(self, prototypes, layer_width=1024, foreground=None):
        super().__init__()
        if prototypes.ndim != 3 or prototypes.shape[:2] != (2, 6):
            raise ValueError("Expected six paired positive/negative prototypes")
        if not torch.isfinite(prototypes).all():
            raise ValueError("Nonfinite prototype")
        self.register_buffer("prototypes", prototypes.detach().float().clone())
        self.shared_foreground = foreground is not None
        self.foreground = foreground if self.shared_foreground else QwenMaskHead(layer_width)
        self.categories = QwenMaskHead(layer_width)
        # The historical C branches started from identical parameters before their losses diverged.
        if self.shared_foreground:
            self.foreground.requires_grad_(False).eval()
        else:
            self.categories.load_state_dict(self.foreground.state_dict())
        self.visual = nn.Sequential(nn.Conv2d(2*layer_width, 48, 1, bias=False),
                                    nn.BatchNorm2d(48), nn.SiLU())
        self.context = nn.Conv2d(48*2 + 6, 48, 1)
        self.prompt_context = nn.Parameter(torch.zeros(2,1,prototypes.shape[-1]))
        self.prompt_project = nn.Linear(prototypes.shape[-1],48,bias=False)
        self.gate_weight = nn.Parameter(torch.ones(1,6,1,1))
        self.fg_weight = nn.Parameter(torch.tensor(0.1))
        self.cls_weight = nn.Parameter(torch.tensor(0.1))

    def train(self, mode=True):
        super().train(mode)
        if self.shared_foreground:
            self.foreground.eval()
        return self

    def forward(self, features, gate_logits):
        if gate_logits.ndim != 4 or gate_logits.shape[:2] != (len(features),6):
            raise ValueError("Expected six spatial gate-logit maps for each window")
        visual=self.visual(features)
        gates=F.interpolate(gate_logits.float().sigmoid(),size=visual.shape[-2:],mode="bilinear",align_corners=False)
        surrounding=F.avg_pool2d(visual,5,1,2,count_include_pad=False)
        local=F.normalize(self.context(torch.cat((visual,surrounding,gates),dim=1)).float(),dim=1,eps=1e-6)
        query=F.normalize(self.prompt_project(self.prototypes+self.prompt_context).float(),dim=-1,eps=1e-6)
        score_pos=F.conv2d(local, query[0,:,:,None,None]).float()
        score_neg=F.conv2d(local, query[1,:,:,None,None]).float()
        # Independent class evidence supports co-occurring defects and multiple locations per tile.
        evidence=10.0*(score_pos-score_neg) + self.gate_weight*(2*gates-1)
        window_logits=evidence.flatten(2).topk(4,dim=2).values.mean(2)
        base=self.foreground(features)
        cls=self.categories(features)
        dense=F.interpolate(evidence,size=base.shape[-2:],mode="bilinear",align_corners=False)
        return base+self.fg_weight*dense, cls+self.cls_weight*dense, window_logits


def conv_block(a,b,stride):
    return nn.Sequential(nn.Conv2d(a,b,3,stride,1,bias=False),nn.GroupNorm(8,b),nn.SiLU())


class Handoff(nn.Module):
    def __init__(self,base,kind):
        super().__init__()
        if kind not in FINE:raise ValueError(kind)
        self.base=base
        self.kind=kind
        self.fusion=None
        if kind in ("dense","max_fusion"):
            self.fusion=nn.Sequential(conv_block(7,16,1),nn.Conv2d(16,12,3,padding=1))
            nn.init.zeros_(self.fusion[-1].weight);nn.init.zeros_(self.fusion[-1].bias)

    def forward(self,features,gray,coarse):
        if coarse.shape[1:]!=(6,256,256) or gray.shape[1:]!=(1,256,256):
            raise ValueError("Expected native, colocated 256px image and six response planes")
        if self.kind=="avg":
            condition=F.adaptive_avg_pool2d(coarse,(32,32))
        elif self.kind=="dense":
            condition=coarse
        else:
            condition=F.max_pool2d(coarse,8,8)
        fg,cl,win=self.base(features,condition)
        if self.fusion is not None:
            context=condition.float().sigmoid()
            if context.shape[-2:]!=gray.shape[-2:]:
                context=F.interpolate(context,size=gray.shape[-2:],mode="bilinear",align_corners=False)
            correction=self.fusion(torch.cat((2*gray-1,2*context-1),dim=1))
            df,dc=F.interpolate(correction,size=fg.shape[-2:],mode="bilinear",align_corners=False).chunk(2,dim=1)
            fg,cl=fg+df,cl+dc
        return fg,cl,win


def native_joint(fg,cl):
    return F.interpolate(fg.float().amax(1,keepdim=True).sigmoid()*cl.float().softmax(1),size=(256,256),
                         mode="bilinear",align_corners=False,antialias=True)


class Router(nn.Module):
    def __init__(self):
        super().__init__()
        self.shallow=nn.Sequential(conv_block(1024,32,1),conv_block(32,24,1))
        self.visual=nn.Conv2d(24,6,1)
        self.language=nn.Linear(512,24,bias=False)
    def forward(self,grid,prototypes):
        h=self.shallow(grid[:,:1024].float())
        h=F.interpolate(h,(256,256),mode="bilinear",align_corners=False)
        query=F.normalize(self.language(prototypes).float(),dim=-1)
        semantic=8*F.conv2d(F.normalize(h.float(),dim=1),(query[0]-query[1])[:,:,None,None])
        return self.visual(h).float(),semantic


class PrecisionHead(nn.Module):
    def __init__(self,prototypes,routed=False):
        super().__init__()
        self.register_buffer("prototypes",prototypes.clone())
        self.image=nn.Sequential(conv_block(13,24,1),conv_block(24,32,1))
        self.text=nn.Linear(512,32,bias=False)
        self.fg=nn.Parameter(torch.zeros(1))
        self.cls=nn.Parameter(torch.zeros(1))
        self.router=Router() if routed else None
        self.route_gain=nn.Parameter(torch.zeros(())) if routed else None
    def forward(self,gray,coarse,base,condition=None):
        pf=base.sum(1,keepdim=True).clamp(1e-6,1-1e-6)
        cls=base.clamp_min(1e-12).log()
        visual=self.image(torch.cat((gray*2-1,coarse.sigmoid()*2-1,base*2-1),1))
        query=F.normalize(self.text(self.prototypes).float(),dim=-1)
        margin=8*F.conv2d(F.normalize(visual.float(),dim=1),(query[0]-query[1])[:,:,None,None])
        if condition is not None:
            margin=margin+self.route_gain*(condition.sigmoid()*2-1)
        logits_fg=torch.logit(pf)+self.fg*margin.amax(1,keepdim=True)
        logits_cls=cls+self.cls*margin
        joint=logits_fg.sigmoid()*logits_cls.softmax(1)
        return joint,margin,logits_fg,logits_cls


def peak_scores(maps):
    planes=F.interpolate(maps.float(),(640,640),mode="bilinear",align_corners=False).sigmoid()
    return torch.stack([planes[...,y:b,x:r].amax((1,2,3)) for x,y,r,b in TILES],dim=1)


def plane(x,indices):
    return torch.stack([x[...,y:b,l:r] for l,y,r,b in [TILES[k] for k in indices]])
