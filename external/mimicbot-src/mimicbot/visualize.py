import torch
from torchviz import make_dot

from mimicbot import MimicBot

SPATIAL_SHAPE = (43, 17, 28)
NON_SPATIAL_INPUTS = 115

# visualize MimicBot using make_dot
x_spatial = torch.randn((1, *SPATIAL_SHAPE))
x_non_spatial = torch.randn((1, NON_SPATIAL_INPUTS))
mimicbot = MimicBot(SPATIAL_SHAPE, NON_SPATIAL_INPUTS)
output = mimicbot(x_spatial, x_non_spatial)

dot = make_dot(output, params=dict(mimicbot.named_parameters()))
dot.render('out/mimicbot.gv', view=True)
