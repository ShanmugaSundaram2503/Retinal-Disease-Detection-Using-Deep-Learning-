"""Build the presentation from your real results: python make_slides.py"""
import csv
from pathlib import Path

from pptx import Presentation
from pptx.util import Inches

results = Path("outputs/comparison.csv")
if not results.exists():
    raise SystemExit("Run src/evaluate.py first.")
rows = list(csv.DictReader(results.open()))
best = max(rows, key=lambda r: float(r["val_f1"]))
deck = Presentation()


def slide(title, lines):
    s = deck.slides.add_slide(deck.slide_layouts[1])
    s.shapes.title.text = title
    s.placeholders[1].text = "\n".join(lines)


slide("Retinal Disease Detection on OCT", [
    "4 classes: CNV, DME, DRUSEN, NORMAL", "Educational prototype"])
slide("Methodology", [
    "Patient-wise split", "224x224, augmentation, normalisation",
    "Custom CNN and 4 pretrained models", "Grad-CAM and Streamlit app"])
slide("Test results (macro F1 / accuracy)",
      [f"{r['model']}: {r['f1']} / {r['accuracy']}" for r in rows])
slide("Key finding", [
    f"Selected on validation: {best['model']}",
    f"Test F1 {best['f1']}, {best['ms_per_image']} ms per image"])
matrix = Path("outputs", best["model"], "confusion.png")
s = deck.slides.add_slide(deck.slide_layouts[5])
s.shapes.title.text = "Confusion matrix"
s.shapes.add_picture(str(matrix), Inches(2), Inches(1.8), height=Inches(5))
slide("Challenges and future work", [
    "Limited, single-source style dataset", "External validation needed",
    "Confidence calibration and non-OCT rejection"])
deck.save("presentation.pptx")
print("Saved presentation.pptx")
