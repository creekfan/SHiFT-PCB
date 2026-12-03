import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import frozen_ops as sw
from .frozen_ops import encode_grid,window_evidence,peak_scores,plane,native_joint

class Forward(nn.Module):
    def select(self,image,rule):
        if image.size!=(640,640):raise ValueError("Expected native 640px input")
        gray=image.convert("L");board=torch.from_numpy(np.array(gray)).cuda()[None].float()/255
        pipe=self.frozen.pipeline
        grid=encode_grid(pipe.processor,pipe.tower,[gray.convert("RGB")])
        co=pipe.decoder.foreground(grid);cond=None
        if self.settings:
            v,t=self.head.router(grid,self.head.prototypes)
            cond=F.interpolate((v+t)/2,(640,640),mode="bilinear",align_corners=False)[0]
        if rule=="all":selected=list(range(9))
        elif rule=="default":selected=(window_evidence(co)[0][0]>=.5).nonzero().flatten().tolist()
        else:
            threshold=self.settings[rule]["threshold"]
            scores=peak_scores(v if rule.startswith("visual") else t)[0]
            selected=(scores>=threshold).nonzero().flatten().tolist()
        return gray,board,co[0],cond,selected

    @torch.inference_mode()
    def probabilities(self,image,rule):
        gray,board,co,cond,selected=self.select(image,rule);out=[]
        for j in range(0,len(selected),4):
            sub=selected[j:j+4];grid=self.frozen.pipeline.encode_tiles(gray,sub);g,z=plane(board,sub),plane(co,sub)
            fg,cl,_=self.frozen.fine(grid,g,z);joint=native_joint(fg,cl)
            out.append(joint if self.head is None else self.head(g,z,joint,plane(cond,sub) if cond is not None else None)[0])
        w=self.frozen.pipeline.blend
        joint=sw.fuse_probabilities(torch.cat(out),selected,w) if out else w.new_zeros((6,640,640))
        return joint,selected

    @torch.inference_mode()
    def forward(self,image,rule):
        joint,selected=self.probabilities(image,rule)
        return sw.components(joint),selected
