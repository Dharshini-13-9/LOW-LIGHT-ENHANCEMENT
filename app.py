import base64, io

import torch
import torch.nn as nn
import torchvision.transforms as T
from flask import Flask, render_template, request
from PIL import Image, ImageOps

torch.set_num_threads(1)


class UNetAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        block = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.ReLU())
        self.enc1, self.pool1 = block(3, 64), nn.MaxPool2d(2)
        self.enc2, self.pool2 = block(64, 128), nn.MaxPool2d(2)
        self.bottleneck = block(128, 256)
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec1 = block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = block(128, 64)
        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))
        d1 = self.dec1(torch.cat([self.up1(b), e2], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e1], dim=1))
        return torch.sigmoid(self.final(d2))


model = UNetAutoencoder()
model.load_state_dict(torch.load("Improved_LowLight_Model.pth", map_location="cpu", weights_only=True))
model.eval()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def data_url(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template("index.html")
    try:
        img = ImageOps.exif_transpose(Image.open(request.files["image"])).convert("RGB")
    except OSError:
        return render_template("index.html", error="That file couldn’t be read. Choose a JPG or PNG photo."), 400
    img.thumbnail((1024, 1024))
    x = T.Compose([T.Resize((256, 256)), T.ToTensor()])(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)[0]
    result = T.ToPILImage()(out).resize(img.size)
    return render_template("index.html", before=data_url(img), after=data_url(result))


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", error="That photo is over 10 MB. Choose a smaller one."), 413


if __name__ == "__main__":
    app.run()
