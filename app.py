import base64, io
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torchvision.transforms as T
from flask import Flask, request
from PIL import Image

class UNetAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU()
        )
        self.pool1 = nn.MaxPool2d(2)

        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        )
        self.pool2 = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU()
        )

        # Decoder
        self.up1 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.ReLU()
        )

        self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU()
        )

        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):

        # Encoder
        e1 = self.enc1(x)
        p1 = self.pool1(e1)

        e2 = self.enc2(p1)
        p2 = self.pool2(e2)

        # Bottleneck
        b = self.bottleneck(p2)

        # Decoder + Skip Connections
        d1 = self.up1(b)
        d1 = torch.cat([d1, e2], dim=1)
        d1 = self.dec1(d1)

        d2 = self.up2(d1)
        d2 = torch.cat([d2, e1], dim=1)
        d2 = self.dec2(d2)

        return torch.sigmoid(self.final(d2))


model = UNetAutoencoder()
model.load_state_dict(torch.load("Improved_LowLight_Model.pth", map_location="cpu"))
model.eval()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
FORM = """<h2>Low-Light Image Enhancement</h2>
<form method=post enctype=multipart/form-data>
<input type=file name=image accept="image/*" required> <button>Enhance</button></form>"""

def tag(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    data = base64.b64encode(buf.getvalue()).decode()
    return f'<img src="data:image/png;base64,{data}" style="max-width:48%">'

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return FORM
    try:
        img = Image.open(request.files["image"]).convert("RGB")
        img.thumbnail((1024, 1024))
    except OSError:
        return FORM + "<p>That file is not a readable image.</p>", 400
    x = T.Compose([T.Resize((256, 256)), T.ToTensor()])(img).unsqueeze(0)
    with torch.no_grad():
        out = model(x)[0]
    result = T.ToPILImage()(out).resize(img.size)
    return FORM + tag(img) + " " + tag(result)

if __name__ == "__main__":
    app.run()
