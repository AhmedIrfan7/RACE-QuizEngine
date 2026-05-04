import sys
import os

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, src_path)


def test_clean_text():
    from preprocessing import clean_text
    result = clean_text("Hello, World! 123")
    assert result == "hello world", "clean_text failed: got " + result
    print("test_clean_text passed.")


def test_remove_stopwords():
    from preprocessing import remove_stopwords
    result = remove_stopwords("the cat sat on the mat")
    assert "the" not in result.split(), "stopword 'the' not removed"
    print("test_remove_stopwords passed.")


if __name__ == "__main__":
    test_clean_text()
    test_remove_stopwords()
    print("All tests passed.")