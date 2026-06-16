# SUAS 2026 Synthetic Dataset Pipeline

## Quick Start

### 1. Install BlenderProc
```bash
pip install blenderproc
```

### 2. Set up folder structure
```
suas_dataset_pipeline/
├── generate_dataset.py
├── convert_coco_to_yolo.py
├── assets/
│   ├── tents/           ← put .glb files here
│   ├── mannequins/      ← put .glb files here
│   ├── debris/          ← put .glb files here (vehicles, chairs, tarps, etc.)
│   └── vegetation/      ← put .glb files here (bushes, shrubs)
├── ground_textures/     ← put Google Earth screenshots here (.jpg/.png)
└── output/              ← generated automatically
```

### 3. Generate dataset
```bash
# Generate 500 images (takes ~2-4 hours depending on GPU)
blenderproc run generate_dataset.py --num_images 500 --render_samples 128

# Quick test run (low quality, fast)
blenderproc run generate_dataset.py --num_images 10 --render_samples 32
```

### 4. Convert to YOLO format
```bash
python convert_coco_to_yolo.py \
    --coco_json ./output/coco_annotations.json \
    --output_dir ./yolo_dataset
```

### 5. Train YOLO
```bash
pip install ultralytics
yolo detect train data=./yolo_dataset/dataset.yaml model=yolo11m.pt epochs=100 imgsz=640
```

---

## Camera Parameters (Arducam IMX477 + 16mm lens)

| Parameter              | Value              |
|------------------------|--------------------|
| Sensor                 | 6.287 x 4.712 mm  |
| Resolution             | 4032 x 3040 px    |
| Focal Length           | 16 mm              |

| Altitude | Ground Footprint  | GSD         | Tent (~2m) | Mannequin (~1.8x0.5m) |
|----------|-------------------|-------------|------------|------------------------|
| 150 ft   | 17.97 x 13.46 m  | 0.446 cm/px | ~449 px    | ~404 x 112 px          |
| 200 ft   | 23.96 x 17.95 m  | 0.594 cm/px | ~337 px    | ~303 x 84 px           |
| 300 ft   | 35.94 x 26.93 m  | 0.891 cm/px | ~224 px    | ~202 x 56 px           |
| 400 ft   | 47.91 x 35.91 m  | 1.188 cm/px | ~168 px    | ~151 x 42 px           |

## Changing Camera

Edit `CAMERA_CONFIG` in `generate_dataset.py`:
```python
CAMERA_CONFIG = {
    "sensor_width_mm": 6.287,    # ← your sensor width
    "sensor_height_mm": 4.712,   # ← your sensor height
    "focal_length_mm": 16.0,     # ← your lens focal length
    "image_width_px": 4032,      # ← your capture resolution
    "image_height_px": 3040,     # ← your capture resolution
}
```

## Asset Checklist

### Tents (target class)
- [ ] Red pop-up tent
- [ ] Blue pop-up tent
- [ ] Green pop-up tent
- [ ] Orange pop-up tent
- [ ] Grey/white pop-up tent
- [ ] Camo pop-up tent
- [ ] 2-person dome tent variant
→ Download from: Sketchfab (filter: downloadable, .glb format)

### Mannequins (target class)
- [ ] Standing mannequin (white)
- [ ] Sitting mannequin
- [ ] Lying flat mannequin
- [ ] Face-down mannequin
- [ ] Flesh-toned mannequin
→ Download from: Sketchfab, CGTrader

### Debris (distractors — NOT annotated)
- [ ] Pickup truck / SUV
- [ ] Folding table
- [ ] Camping chair
- [ ] Cooler / storage bin
- [ ] Tarp / sleeping bag
- [ ] Backpack / duffel bag
- [ ] Barrel / drum
- [ ] Wooden pallet
- [ ] Traffic cone
- [ ] Portable generator
→ These teach the model what is NOT a target

### Vegetation (for occlusion)
- [ ] Low bush / shrub (3-4 variants)
- [ ] Tall grass clump
- [ ] Small tree / sapling
→ Critical: mannequins WILL be partially hidden at competition

## Tips

- **Start small**: Generate 10 images first, visually inspect them, then scale up
- **Render samples**: 128 is a good balance; 256 for final quality, 32 for quick tests
- **GPU matters**: An NVIDIA GPU with CUDA cuts render time ~5-10x vs CPU
- **Mix real data**: Even 50 real aerial photos mixed in will dramatically improve performance
- **Negative images**: 10% of images have no targets — prevents false positive spam
