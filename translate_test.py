
from deep_translator import GoogleTranslator

spanish_text = """
En las décadas de 1970 y 1980, un espíritu generoso
impregnaba Internet.
"""

translator = GoogleTranslator(
    source="auto",
    target="en"
)

english_text = translator.translate(spanish_text)

print("English Translation:")
print(english_text)

