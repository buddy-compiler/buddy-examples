import torch
from models import MobileNetSkipAdd

def build_model():
    torch.manual_seed(0)
    model = MobileNetSkipAdd(output_size=(224, 224), pretrained=False)
    model.eval()
    return model


def prepare_input(rgb):
    x = torch.from_numpy(rgb)
    x_chw = x.permute(2, 0, 1)
    x_batch = x_chw.unsqueeze(0)
    x_input = x_batch.float()
    return x_input
