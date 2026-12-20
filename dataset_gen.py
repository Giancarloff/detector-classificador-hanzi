
from PIL import Image, ImageDraw, ImageFont
import pandas as pd
import os

# Configurations
FONT_PATH = "data/Source Han Sans CN Light.otf"
FONT_SIZE = 64
IMAGE_SIZE = (84, 84)

BACKGROUND_COLOR = 255
TEXT_COLOR = 0

OUTPUT_DIR = "data/cnn/100/val"

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load font
font = ImageFont.truetype(FONT_PATH, FONT_SIZE)

# Load characters
df = pd.read_csv("data/characters.csv")
hanzi_list = df["汉字"].dropna().tolist()

# Generate images
generated = 0

for hanzi in hanzi_list[:100]: # limit

    # Create character directory
    char_dir = os.path.join(OUTPUT_DIR, hanzi)
    os.makedirs(char_dir, exist_ok=True)

    # Create blank grayscale image
    image = Image.new("L", IMAGE_SIZE, BACKGROUND_COLOR)
    draw = ImageDraw.Draw(image)

    # Center character
    bbox = font.getbbox(hanzi)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    position = (
        (IMAGE_SIZE[0] - w) // 2 - bbox[0],
        (IMAGE_SIZE[1] - h) // 2 - bbox[1]
    )

    draw.text(position, hanzi, font=font, fill=TEXT_COLOR)

    # Save image
    image_path = os.path.join(char_dir, f"{generated}.png")
    image.save(image_path)

    generated += 1

    print(f"Generated: {hanzi} -> {image_path}")

print(f"\nGenerated {generated} images.")
