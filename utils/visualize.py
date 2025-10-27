from PIL import Image, ImageDraw
from pathlib import Path

def visualize_detections(img, preds, output_dir, filename=None):
    if not isinstance(img, Image.Image):
        img = Image.open(img).convert("RGB")
    draw = ImageDraw.Draw(img)
    for pred in preds:
        x1,y1,x2,y2,conf,cls = pred
        draw.rectangle([x1,y1,x2,y2], outline="red", width=2)
        draw.text((x1,y1), f"{int(cls)}:{conf:.2f}", fill="red")
    
    # Use provided filename or try to get from image
    if filename is None:
        filename = getattr(img, 'filename', 'detections.png')
        filename = Path(filename).name if filename else 'detections.png'
    
    save_path = Path(output_dir)/f"vis_{filename}"
    img.save(save_path)