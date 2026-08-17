import docx
import sys
import glob

def read_docx(file_path):
    print(f"--- Reading {file_path} ---")
    try:
        doc = docx.Document(file_path)
        for para in doc.paragraphs:
            if para.text.strip():
                print(para.text)
    except Exception as e:
        print(f"Failed to read {file_path}: {e}")

if __name__ == '__main__':
    for file in sys.argv[1:]:
        read_docx(file)
