import torch
from swift import SwiftTrainer, SwiftArguments
from .regularizer import HCARRegularizer

class HCARTrainer(SwiftTrainer):
    def __init__(self, model, tokenizer, args: SwiftArguments, anchor_data=None):
        super().__init__(model, tokenizer, args)
        self.anchor_data = anchor_data
        self.reg = HCARRegularizer(args.lambda_anchor, args.delta)

    def compute_loss(self, model, inputs, return_outputs=False):
        outputs = model(**inputs)
        loss_sft = outputs.loss
        conf_old = inputs.get("conf_old", None)
        conf_new = inputs.get("conf_new", None)
        loss_reg = self.reg.compute_loss(conf_old, conf_new) if conf_old is not None else 0.0
        loss = loss_sft + loss_reg
        return (loss, outputs) if return_outputs else loss
