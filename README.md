# 🏠 FloorPlan2JSON — Automatic Architectural Geometry Extraction

> A prototype to extract wall geometry from floor plan images and convert it into structured JSON format. Built for a test task in computer vision and machine learning.

This project demonstrates a robust pipeline capable of processing diverse floor plan styles:
- Printed architectural drawings (Plan 1)
- Hand-drawn sketches on grid paper (Plan 2)
- Technical black-and-white schematics (Plan 3)

## 🚀 Features

✅ Extracts walls as polylines (JSON output)  
✅ Handles perspective distortion and noise  
✅ Detects door openings (optional bonus)  
✅ Works on real-world messy images  
✅ Clean, modular, well-documented code

## 📤 Output Example (`outputs/plan_01.json`)

```json
{
  "meta": { "source": "plan_01.png" },
  "walls": [
    { "id": "w1", "points": [[120, 80], [120, 320]] }
  ]
}
git clone https://github.com/Stanislav-MSS/floorplan-ml-test.git
cd floorplan-ml-test
pip install -r requirements.txt
python main.py --input sample_inputs --output outputs

---

### 📄 `main.py`

```bash
cat > main.py << 'EOF'
import os
import json
import argparse
from pipeline import process_floorplan

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "-i", required=True, help="Input folder with floor plan images")
    parser.add_argument("--output", "-o", default="outputs", help="Output folder for JSON results")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    for fname in sorted(os.listdir(args.input)):
        if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
            input_path = os.path.join(args.input, fname)
            print(f"🚀 Processing: {fname}")
            try:
                result = process_floorplan(input_path)
                output_path = os.path.join(args.output, os.path.splitext(fname)[0] + ".json")
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)
                print(f"✅ Saved: {output_path}")
            except Exception as e:
                print(f"❌ Error processing {fname}: {e}")

if __name__ == "__main__":
    main()
