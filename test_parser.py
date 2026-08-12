from app.parser.text_parser import extract_text_from_txt


def main():
    text = extract_text_from_txt("data/resumes/sample_resume.txt")

    print("Extracted Resume:")
    print("------------------")
    print(text)


if __name__ == "__main__":
    main()
    