
from PIL import (
    Image, ImageDraw, ImageFont,
    ImageEnhance, ImageFilter
)

import pandas as pd
import os
import random
import json


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = "data"

FONT_PATH_LIST = [
    os.path.join(DATA_DIR, "Source Han Sans CN Light.otf")
]

FONT_SIZE = 64
IMAGE_SIZE = (84, 84)

BACKGROUND_COLOR = 255
TEXT_COLOR = 0

# OUTPUT_DIR = os.path.join(DATA_DIR, "cnn", "100", "test")
OUTPUT_DIR = os.path.join(DATA_DIR, "cnn", "100", "train")

CHARACTERS_CSV = os.path.join(DATA_DIR, "characters.csv")
FONT_DICT_PATH = os.path.join(DATA_DIR, "font_hanzi_dict.json")

NUM_CLASSES = 100
DISTORTED_NUM = 5

# If no matching font key is found in the dictionary,
# attempt rendering anyway instead of silently skipping.
USE_FONT_SUPPORT_DICT = True

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# ============================================================
# INITIALIZATION
# ============================================================

print("=" * 60)
print("HANZI DATASET GENERATOR")
print("=" * 60)

print("Working directory:", os.getcwd())

for path in FONT_PATH_LIST:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Font not found: {path}")

if not os.path.isfile(CHARACTERS_CSV):
    raise FileNotFoundError(f"CSV not found: {CHARACTERS_CSV}")

if not os.path.isfile(FONT_DICT_PATH):
    raise FileNotFoundError(f"Font dictionary not found: {FONT_DICT_PATH}")


# Load font support dictionary
with open(FONT_DICT_PATH, "r", encoding="utf-8") as f:
    font_hanzi_dict = json.load(f)

print("\nAvailable font dictionary keys:")

for key in font_hanzi_dict.keys():
    print(" -", key)


# Load characters
hanzi_list = (
    pd.read_csv(CHARACTERS_CSV)["汉字"]
    .dropna()
    .astype(str)
    .tolist()
)

# Remove duplicates while preserving order
hanzi_list = list(dict.fromkeys(hanzi_list))

hanzi_list = hanzi_list[:NUM_CLASSES]

print("\nSelected characters:", hanzi_list)
print("Number of classes:", len(hanzi_list))


# ============================================================
# FONT DICTIONARY LOOKUP
# ============================================================

def normalize_font_name(name):
    """
    Normalize font names to avoid mismatches involving
    capitalization, spaces and underscores.
    """
    return (
        name.lower()
        .replace(" ", "")
        .replace("_", "")
        .replace("-", "")
    )


def get_font_support(font_name):
    """
    Find the font in the support dictionary.
    """

    normalized_name = normalize_font_name(font_name)

    for key, characters in font_hanzi_dict.items():

        if normalize_font_name(key) == normalized_name:

            print(f"Matched font dictionary: {key}")

            return set(characters)

    print(
        f"WARNING: Font '{font_name}' "
        "was not found in the support dictionary."
    )

    if USE_FONT_SUPPORT_DICT:
        print("Falling back to direct rendering attempts.")

    return None


# ============================================================
# IMAGE DISTORTION
# ============================================================

def distort_image(image):

    # Random rotation
    image = image.rotate(
        random.uniform(-10, 10),
        fillcolor=BACKGROUND_COLOR
    )

    # Gaussian blur
    image = image.filter(
        ImageFilter.GaussianBlur(
            radius=random.uniform(0, 1.5)
        )
    )

    # Brightness
    enhancer = ImageEnhance.Brightness(image)

    image = enhancer.enhance(
        random.uniform(0.7, 1.3)
    )

    return image


# ============================================================
# CHARACTER RENDERING
# ============================================================

def render_character(hanzi, font):

    image = Image.new(
        "L",
        IMAGE_SIZE,
        BACKGROUND_COLOR
    )

    draw = ImageDraw.Draw(image)

    bbox = font.getbbox(hanzi)

    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]

    position = (
        (IMAGE_SIZE[0] - width) // 2 - bbox[0],
        (IMAGE_SIZE[1] - height) // 2 - bbox[1]
    )

    draw.text(
        position,
        hanzi,
        font=font,
        fill=TEXT_COLOR
    )

    return image


# ============================================================
# DATASET GENERATION
# ============================================================

def generate_images_by_character(
    font_paths,
    hanzi_list,
    output_dir,
    distorted_num=5,
    distorted_only=False
):

    os.makedirs(output_dir, exist_ok=True)

    total_images = 0
    successful_chars = 0
    failed_chars = []

    total_chars = len(hanzi_list)

    print("\nStarting generation...")
    print("Output directory:", os.path.abspath(output_dir))

    for char_index, hanzi in enumerate(hanzi_list, start=1):

        char_dir = os.path.join(output_dir, hanzi)

        os.makedirs(char_dir, exist_ok=True)

        generated_count = 0

        print(
            f"\n[{char_index}/{total_chars}] "
            f"Processing: {hanzi}"
        )

        for font_path in font_paths:

            font_name = os.path.splitext(
                os.path.basename(font_path)
            )[0]

            print("  Font:", font_name)

            supported_chars = get_font_support(font_name)

            # Skip only if dictionary explicitly says unsupported
            if (
                supported_chars is not None
                and USE_FONT_SUPPORT_DICT
                and hanzi not in supported_chars
            ):

                print("  SKIPPED: Character not supported.")
                continue

            try:

                font = ImageFont.truetype(
                    font_path,
                    FONT_SIZE
                )

                image = render_character(
                    hanzi,
                    font
                )

                # Check if rendering produced visible content
                if image.getbbox() is None:
                    print("  WARNING: Empty image.")
                    continue

                # Save clean image
                if not distorted_only:

                    clean_path = os.path.join(
                        char_dir,
                        f"{font_name}_clean.png"
                    )

                    image.save(clean_path)

                    generated_count += 1

                # Save distorted versions
                for i in range(distorted_num):

                    distorted = distort_image(
                        image.copy()
                    )

                    distorted_path = os.path.join(
                        char_dir,
                        f"{font_name}_dist_{i}.png"
                    )

                    distorted.save(distorted_path)

                    generated_count += 1

                print(
                    f"  SUCCESS: {generated_count} images generated."
                )

            except Exception as e:

                print(
                    f"  ERROR processing {hanzi}: {e}"
                )

        total_images += generated_count

        if generated_count > 0:
            successful_chars += 1
        else:
            failed_chars.append(hanzi)

        print(
            f"  Character total: {generated_count} images"
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    print("\n" + "=" * 60)
    print("GENERATION SUMMARY")
    print("=" * 60)

    print("Characters requested:", total_chars)
    print("Characters generated:", successful_chars)
    print("Characters failed:", len(failed_chars))
    print("Total images:", total_images)

    print("Output:", os.path.abspath(output_dir))

    if failed_chars:
        print("\nFailed characters:")

        for char in failed_chars:
            print(" -", char)

    print("\nGeneration finished.")

    return total_images


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    generated = generate_images_by_character(
        font_paths=FONT_PATH_LIST,
        hanzi_list=hanzi_list,
        output_dir=OUTPUT_DIR,
        distorted_num=DISTORTED_NUM,
        distorted_only=False
    )

    print(f"\nFinal result: {generated} images.")
