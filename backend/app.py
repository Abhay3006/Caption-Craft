import os
import time

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms
from PIL import Image


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR,
    "uploads"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "style_caption_model.pth"
)

app = Flask(__name__)

# Allow requests from the Vercel frontend.
# This can be restricted to the final Vercel URL later.
CORS(app)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Maximum uploaded image size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = (
    10 * 1024 * 1024
)

os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# ============================================================
# 2. DEVICE
# ============================================================

device = torch.device("cpu")


print("=" * 60)
print("CAPTIONCRAFT")
print("=" * 60)

print(
    f"Device: {device}"
)

print(
    f"Model path: {MODEL_PATH}"
)

print(
    f"Model exists: {os.path.exists(MODEL_PATH)}"
)

print("=" * 60)


# ============================================================
# 3. LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )


checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)


word2idx = checkpoint["word2idx"]

idx2word = checkpoint["idx2word"]

style2idx = checkpoint["style2idx"]


# ============================================================
# 4. CNN
# ============================================================

class CNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.conv = nn.Sequential(

            nn.Conv2d(
                3,
                16,
                3,
                1,
                1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                2
            ),

            nn.Conv2d(
                16,
                32,
                3,
                1,
                1
            ),

            nn.ReLU(),

            nn.MaxPool2d(
                2
            ),

            nn.Flatten(),

            nn.Linear(
                32 * 16 * 16,
                128
            )

        )

    def forward(
        self,
        x
    ):

        return self.conv(x)


# ============================================================
# 5. DECODER
# ============================================================

class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size
    ):

        super().__init__()

        self.embed = nn.Embedding(
            vocab_size,
            64
        )

        self.style_embed = nn.Embedding(
            5,
            16
        )

        self.lstm = nn.LSTM(
            64 + 128 + 16,
            128,
            batch_first=True
        )

        self.fc = nn.Linear(
            128,
            vocab_size
        )

    def forward(
        self,
        features,
        captions,
        style_ids
    ):

        embeddings = self.embed(
            captions
        )

        style_vec = self.style_embed(
            style_ids
        )

        style_vec = (
            style_vec
            .unsqueeze(1)
            .repeat(
                1,
                embeddings.size(1),
                1
            )
        )

        features = (
            features
            .unsqueeze(1)
            .repeat(
                1,
                embeddings.size(1),
                1
            )
        )

        x = torch.cat(
            (
                features,
                embeddings,
                style_vec
            ),
            dim=2
        )

        out, _ = self.lstm(
            x
        )

        return self.fc(
            out
        )


# ============================================================
# 6. CREATE MODEL
# ============================================================

encoder = CNN().to(
    device
)

decoder = Decoder(
    len(word2idx)
).to(
    device
)


encoder.load_state_dict(
    checkpoint["encoder"]
)

decoder.load_state_dict(
    checkpoint["decoder"]
)


encoder.eval()
decoder.eval()


print(
    "Model loaded successfully."
)

print(
    f"Vocabulary size: {len(word2idx)}"
)

print(
    f"Styles: {style2idx}"
)

print("=" * 60)


# ============================================================
# 7. IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([

    transforms.Resize(
        (
            64,
            64
        )
    ),

    transforms.ToTensor()

])


# ============================================================
# 8. CAPTION GENERATION
# ============================================================

def generate_caption(
    image,
    style_id
):

    image = transform(
        image
    ).unsqueeze(0)

    image = image.to(
        device
    )

    style_tensor = torch.tensor(
        [style_id],
        dtype=torch.long,
        device=device
    )

    caption = []

    input_word = torch.zeros(
        (
            1,
            1
        ),
        dtype=torch.long,
        device=device
    )

    with torch.no_grad():

        features = encoder(
            image
        )

        for _ in range(10):

            output = decoder(
                features,
                input_word,
                style_tensor
            )

            probs = F.softmax(
                output[0, -1],
                dim=0
            )

            word_idx = torch.multinomial(
                probs,
                1
            ).item()

            word = idx2word.get(
                word_idx,
                ""
            )

            if word == "":
                break

            # Don't add padding token
            if word == "<pad>":
                break

            caption.append(
                word
            )

            input_word = torch.tensor(
                [
                    [
                        word_idx
                    ]
                ],
                dtype=torch.long,
                device=device
            )

    return " ".join(
        caption
    )


# ============================================================
# 9. HEALTH CHECK
# ============================================================

@app.route(
    "/health",
    methods=["GET"]
)
def health():

    return jsonify(
        {
            "status": "healthy",
            "model_loaded": True
        }
    )


# ============================================================
# 10. GENERATE CAPTIONS
# ============================================================

@app.route(
    "/generate",
    methods=["POST"]
)
def generate_captions():

    # --------------------------------------------------------
    # Start end-to-end server-side timer
    # --------------------------------------------------------

    end_to_end_start = (
        time.perf_counter()
    )

    try:

        # ----------------------------------------------------
        # IMAGE VALIDATION
        # ----------------------------------------------------

        if "image" not in request.files:

            return jsonify(
                {
                    "error":
                    "No image uploaded"
                }
            ), 400


        file = request.files["image"]


        if file.filename == "":

            return jsonify(
                {
                    "error":
                    "Invalid file"
                }
            ), 400


        # ----------------------------------------------------
        # STYLE
        # ----------------------------------------------------

        style = request.form.get(
            "style",
            "casual"
        ).lower()


        if style not in style2idx:

            style = "casual"


        style_id = style2idx[
            style
        ]


        # ----------------------------------------------------
        # SAVE IMAGE
        # ----------------------------------------------------

        filename = secure_filename(
            file.filename
        )


        if not filename:

            return jsonify(
                {
                    "error":
                    "Invalid filename"
                }
            ), 400


        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )


        file.save(
            filepath
        )


        # ----------------------------------------------------
        # OPEN IMAGE
        # ----------------------------------------------------

        image = Image.open(
            filepath
        ).convert(
            "RGB"
        )


        # ----------------------------------------------------
        # GENERATE 4 CAPTIONS
        # ----------------------------------------------------

        captions = []


        for _ in range(4):

            captions.append(
                {
                    "caption":
                        generate_caption(
                            image,
                            style_id
                        ),

                    "hashtags":
                        f"#{style} #ai #caption"
                }
            )


        # ----------------------------------------------------
        # END-TO-END LATENCY
        # ----------------------------------------------------

        end_to_end_latency_ms = (

            time.perf_counter()
            -
            end_to_end_start

        ) * 1000


        # ----------------------------------------------------
        # TERMINAL ONLY
        # ----------------------------------------------------

        print(
            f"End-to-End Latency: "
            f"{end_to_end_latency_ms:.2f} ms",
            flush=True
        )


        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify(
            {
                "captions":
                    captions
            }
        )


    except Exception as e:

        # ----------------------------------------------------
        # END-TO-END LATENCY FOR FAILED REQUEST
        # ----------------------------------------------------

        end_to_end_latency_ms = (

            time.perf_counter()
            -
            end_to_end_start

        ) * 1000


        print(
            f"End-to-End Latency: "
            f"{end_to_end_latency_ms:.2f} ms",
            flush=True
        )


        print(
            f"Error: {str(e)}",
            flush=True
        )


        return jsonify(
            {
                "error":
                    str(e)
            }
        ), 500


# ============================================================
# 11. DELETE UPLOADED FILE
# ============================================================

@app.route(
    "/delete",
    methods=["POST"]
)
def delete_file():

    data = request.get_json(
        silent=True
    ) or {}


    filename = data.get(
        "filename"
    )


    if filename:

        filename = secure_filename(
            filename
        )


        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )


        if os.path.exists(
            filepath
        ):

            os.remove(
                filepath
            )


    return jsonify(
        {
            "status":
                "deleted"
        }
    )


# ============================================================
# 12. SERVE UPLOADED FILES
# ============================================================

@app.route(
    "/uploads/<filename>"
)
def uploaded_file(
    filename
):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ============================================================
# 13. APPLICATION START
# ============================================================

if __name__ == "__main__":

    port = int(
        os.environ.get(
            "PORT",
            5000
        )
    )


    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )