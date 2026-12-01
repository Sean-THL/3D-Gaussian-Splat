"""Small CNN + reference/position MLP; no pretrained downloads required."""
import torch
from torch import nn
from Workflow.Learning.observations import HISTORY,FEATURE_SIZE


class VisualPolicy(nn.Module):
    def __init__(self,vector_size=FEATURE_SIZE):
        super().__init__()
        self.vision=nn.Sequential(nn.Conv2d(HISTORY*3,24,5,2,2),nn.ReLU(),
            nn.Conv2d(24,32,3,2,1),nn.ReLU(),nn.Conv2d(32,64,3,2,1),nn.ReLU(),
            nn.Conv2d(64,96,3,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d((3,5)),nn.Flatten(),nn.Linear(1440,128),nn.ReLU())
        self.state=nn.Sequential(nn.Linear(vector_size,64),nn.ReLU(),nn.Linear(64,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(192,128),nn.ReLU(),nn.Linear(128,4))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)

    def forward(self,images,features):
        return self.head(torch.cat([self.vision(images),self.state(features)],dim=1))
