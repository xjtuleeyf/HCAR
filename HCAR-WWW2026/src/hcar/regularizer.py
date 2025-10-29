import torch

class HCARRegularizer:
    def __init__(self, lambda_anchor=0.01, delta=0.05):
        self.lambda_anchor = lambda_anchor
        self.delta = delta

    def compute_loss(self, conf_old, conf_new):
        drift = torch.clamp(conf_old - conf_new - self.delta, min=0.0)
        return self.lambda_anchor * torch.mean(drift)
