import os
import time

# ============================================================
# CPU / PYTORCH OPTIMIZATION
# ============================================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch

torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

import torch.nn as nn
import torch.nn.functional as F

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from werkzeug.utils import secure_filename

from torchvision import transforms
from PIL import Image


# ============================================================
# APPLICATION CONFIGURATION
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

# Allow Vercel frontend to communicate with Render backend.
CORS(app)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Maximum image upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


os.makedirs(
    UPLOAD_FOLDER,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device("cpu")


print("=" * 60, flush=True)
print("CAPTIONCRAFT", flush=True)
print("=" * 60, flush=True)

print(
    f"Device: {device}",
    flush=True
)

print(
    f"PyTorch CPU threads: {torch.get_num_threads()}",
    flush=True
)

print(
    f"Model path: {MODEL_PATH}",
    flush=True
)

print(
    f"Model exists: {os.path.exists(MODEL_PATH)}",
    flush=True
)

print("=" * 60, flush=True)


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )


checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu"
)


word2idx = checkpoint["word2idx"]
idx2word = checkpoint["idx2word"]
style2idx = checkpoint["style2idx"]


# ============================================================
# CNN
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

            nn.MaxPool2d(2),

            nn.Conv2d(
                16,
                32,
                3,
                1,
                1
            ),

            nn.ReLU(),

            nn.MaxPool2d(2),

            nn.Flatten(),

            nn.Linear(
                32 * 16 * 16,
                128
            )
        )


    def forward(self, x):

        return self.conv(x)


# ============================================================
# DECODER
# ============================================================

class Decoder(nn.Module):

    def __init__(self, vocab_size):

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
            .expand(
                -1,
                embeddings.size(1),
                -1
            )
        )

        features = (
            features
            .unsqueeze(1)
            .expand(
                -1,
                embeddings.size(1),
                -1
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

        out, _ = self.lstm(x)

        return self.fc(out)


# ============================================================
# CREATE MODEL
# ============================================================

encoder = CNN()

decoder = Decoder(
    len(word2idx)
)


encoder.load_state_dict(
    checkpoint["encoder"]
)

decoder.load_state_dict(
    checkpoint["decoder"]
)


encoder.eval()
decoder.eval()


# Release checkpoint dictionary after loading
# the model weights.
del checkpoint


print(
    "Model loaded successfully.",
    flush=True
)

print(
    f"Vocabulary size: {len(word2idx)}",
    flush=True
)

print(
    f"Styles: {style2idx}",
    flush=True
)

print("=" * 60, flush=True)


# ============================================================
# IMAGE TRANSFORM
# ============================================================

transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])


# ============================================================
# BATCHED CAPTION GENERATION
# ============================================================

@torch.inference_mode()
def generate_captions_batch(
    image,
    style_id,
    num_captions=4,
    max_length=10
):

    # --------------------------------------------------------
    # IMAGE -> CNN FEATURES
    # --------------------------------------------------------

    image_tensor = transform(
        image
    ).unsqueeze(0)


    # One CNN inference for the image.
    features = encoder(
        image_tensor
    )


    # --------------------------------------------------------
    # DUPLICATE FEATURES FOR CAPTION BATCH
    # --------------------------------------------------------

    features = features.expand(
        num_captions,
        -1
    ).contiguous()


    # --------------------------------------------------------
    # STYLE BATCH
    # --------------------------------------------------------

    style_tensor = torch.full(
        (num_captions,),
        style_id,
        dtype=torch.long
    )


    # --------------------------------------------------------
    # INITIAL TOKEN
    # --------------------------------------------------------

    input_word = torch.zeros(
        (num_captions, 1),
        dtype=torch.long
    )


    # --------------------------------------------------------
    # CAPTION STORAGE
    # --------------------------------------------------------

    captions = [
        []
        for _ in range(num_captions)
    ]


    finished = torch.zeros(
        num_captions,
        dtype=torch.bool
    )


    # --------------------------------------------------------
    # BATCHED DECODING
    # --------------------------------------------------------

    for _ in range(max_length):

        # One decoder call processes all four captions.
        output = decoder(
            features,
            input_word,
            style_tensor
        )


        # Get probability distribution for the
        # last generated token of each caption.
        probs = F.softmax(
            output[:, -1, :],
            dim=1
        )


        # Sample one token for every caption
        # simultaneously.
        next_words = torch.multinomial(
            probs,
            num_samples=1
        )


        # ----------------------------------------------------
        # PROCESS EACH CAPTION
        # ----------------------------------------------------

        for i in range(num_captions):

            if finished[i]:

                continue


            word_idx = next_words[
                i,
                0
            ].item()


            word = idx2word.get(
                word_idx,
                ""
            )


            if not word or word == "<pad>":

                finished[i] = True

                continue


            captions[i].append(
                word
            )


        # Stop if every caption has finished.
        if finished.all():

            break


        # Generated words become the input
        # for the next decoding step.
        input_word = next_words


    # --------------------------------------------------------
    # CLEANUP
    # --------------------------------------------------------

    del image_tensor
    del features
    del style_tensor
    del input_word
    del output
    del probs
    del next_words
    del finished


    # --------------------------------------------------------
    # RETURN CAPTION STRINGS
    # --------------------------------------------------------

    return [
        " ".join(words)
        for words in captions
    ]


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route(
    "/health",
    methods=["GET"]
)
def health():

    return jsonify({
        "status": "healthy",
        "model_loaded": True
    })


# ============================================================
# GENERATE CAPTIONS
# ============================================================

@app.route(
    "/generate",
    methods=["POST"]
)
def generate_captions():

    end_to_end_start = time.perf_counter()

    image = None

    try:

        # ----------------------------------------------------
        # CHECK IMAGE
        # ----------------------------------------------------

        if "image" not in request.files:

            return jsonify({
                "error": "No image uploaded"
            }), 400


        file = request.files["image"]


        if file.filename == "":

            return jsonify({
                "error": "Invalid file"
            }), 400


        # ----------------------------------------------------
        # GET STYLE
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
        # SECURE FILENAME
        # ----------------------------------------------------

        filename = secure_filename(
            file.filename
        )


        if not filename:

            return jsonify({
                "error": "Invalid filename"
            }), 400


        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )


        # ----------------------------------------------------
        # SAVE IMAGE
        # ----------------------------------------------------

        file.save(
            filepath
        )


        # ----------------------------------------------------
        # OPEN IMAGE
        # ----------------------------------------------------

        image = Image.open(
            filepath
        ).convert("RGB")


        # ----------------------------------------------------
        # GENERATE FOUR CAPTIONS AS ONE BATCH
        # ----------------------------------------------------

        generated_captions = (
            generate_captions_batch(
                image=image,
                style_id=style_id,
                num_captions=4,
                max_length=10
            )
        )


        # ----------------------------------------------------
        # FORMAT RESPONSE
        # ----------------------------------------------------

        captions = [
            {
                "caption": caption,
                "hashtags":
                    f"#{style} #ai #caption"
            }
            for caption in generated_captions
        ]


        # ----------------------------------------------------
        # END-TO-END LATENCY
        # ----------------------------------------------------

        end_to_end_latency_ms = (
            time.perf_counter()
            - end_to_end_start
        ) * 1000


        # IMPORTANT:
        # This is printed ONLY in the backend terminal /
        # Render logs. It is NOT returned to the frontend.

        print(
            f"End-to-End Latency: "
            f"{end_to_end_latency_ms:.2f} ms",
            flush=True
        )


        return jsonify({
            "captions": captions
        })


    except Exception as e:

        # ----------------------------------------------------
        # ERROR LATENCY
        # ----------------------------------------------------

        end_to_end_latency_ms = (
            time.perf_counter()
            - end_to_end_start
        ) * 1000


        print(
            f"End-to-End Latency: "
            f"{end_to_end_latency_ms:.2f} ms",
            flush=True
        )


        print(
            f"Generate Error: {str(e)}",
            flush=True
        )


        return jsonify({
            "error": str(e)
        }), 500


    finally:

        # ----------------------------------------------------
        # CLOSE IMAGE
        # ----------------------------------------------------

        if image is not None:

            try:

                image.close()

            except Exception:

                pass


# ============================================================
# DELETE UPLOADED FILE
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


        if os.path.exists(filepath):

            os.remove(
                filepath
            )


    return jsonify({
        "status": "deleted"
    })


# ============================================================
# SERVE UPLOADED FILES
# ============================================================

@app.route(
    "/uploads/<filename>"
)
def uploaded_file(filename):

    return send_from_directory(
        app.config["UPLOAD_FOLDER"],
        filename
    )


# ============================================================
# LOCAL / RENDER START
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