"""
run_pipeline.py
---------------
One-shot pipeline runner. Runs all steps in order:
  1. Generate synthetic landmark data (fast, balanced, 9 poses)
  2. Train the MLP model

Optional flags:
  --use-images   Use image-based landmark extraction instead of direct generation
                 (requires real photos or stick-figure images in data/raw/)
  --skip-gen     Skip data generation (use existing yoga_landmarks.csv)

Usage:
    python run_pipeline.py             # recommended: direct landmark generation
    python run_pipeline.py --use-images
    python run_pipeline.py --skip-gen
"""

import subprocess
import sys
import argparse
from pathlib import Path


def run(cmd: list, step_name: str):
    print(f"\n{'='*62}")
    print(f"  STEP: {step_name}")
    print(f"{'='*62}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    if result.returncode != 0:
        print(f"\n[FAILED] '{step_name}' exited with code {result.returncode}")
        sys.exit(result.returncode)
    print(f"[OK] {step_name} done.\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-images", action="store_true",
                        help="Extract landmarks from images (needs data/raw/ populated)")
    parser.add_argument("--skip-gen", action="store_true",
                        help="Skip data generation (yoga_landmarks.csv already exists)")
    args = parser.parse_args()

    py = sys.executable

    if not args.skip_gen:
        if args.use_images:
            run([py, "src/generate_synthetic_data.py"], "Generate Stick-Figure Images (9 poses)")
            run([py, "src/extract_landmarks.py"],       "Extract MediaPipe Landmarks from Images")
        else:
            run([py, "src/generate_landmark_data.py"],  "Generate Synthetic Landmark Data (9 poses)")

    run([py, "src/train_model.py"], "Train MLP Model")

    print("\n" + "="*62)
    print("  PIPELINE COMPLETE")
    print("="*62)
    print()
    print("  Live webcam prediction:")
    print("      python src/predict.py")
    print()
    print("  Predict on a single image:")
    print("      python src/predict.py --image path/to/image.jpg")
    print()
    print("  Browser demo (Streamlit):")
    print("      streamlit run app.py")
    print()
    print("  Explore in Jupyter:")
    print("      jupyter notebook explore.ipynb")
    print("="*62 + "\n")


if __name__ == "__main__":
    main()
