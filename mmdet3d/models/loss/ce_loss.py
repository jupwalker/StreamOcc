from .base_loss import BaseLoss
import torch.nn.functional as F
import torch
from mmdet.models.builder import LOSSES

@LOSSES.register_module()
class CELoss(BaseLoss):
    
    def __init__(self, weight=1.0, ignore_label=255, loss_name=None,
                 cls_weight=None, input_dict=None, **kwargs):
        super().__init__(weight)
        
        if input_dict is None:
            self.input_dict = {
                'ce_input': 'ce_input',
                'ce_label': 'ce_label'
            }
        else:
            self.input_dict = input_dict
        if loss_name is not None:
            self.loss_name = loss_name
        self.loss_func = self.ce_loss
        self.ignore_label = ignore_label
        self.cls_weight = torch.tensor(cls_weight).cuda() if cls_weight is not None else None
    
    def ce_loss(self, ce_input, ce_label):
        # input: -1, c
        # output: -1, 1
        ce_input = ce_input.float()
        ce_label = ce_label.long()
        ce_loss = F.cross_entropy(ce_input, ce_label, weight=self.cls_weight, 
                                  ignore_index=self.ignore_label)
        return ce_loss