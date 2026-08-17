import pptx
import sys

def inspect_pptx(file_path):
    prs = pptx.Presentation(file_path)
    for i, slide in enumerate(prs.slides):
        print(f"Slide {i + 1}:")
        for shape in slide.shapes:
            if not shape.has_text_frame:
                continue
            print(f"  - Shape Name: {shape.name}")
            print(f"    Text: {shape.text.strip()}")

if __name__ == '__main__':
    inspect_pptx(sys.argv[1])
