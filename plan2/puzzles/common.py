"""Shared helpers for the puzzle generators. Used only to BUILD data, never at inference."""
import hashlib
import re
from fractions import Fraction

NAMES = ("Aarav Aditi Aditya Ananya Arjun Asha Bhavna Dev Divya Farhan Fatima Gaurav Harini Harsh Imran Isha Kabir "
         "Karthik Kavya Lakshmi Leela Manav Meera Neha Nikhil Nisha Omkar Pooja Pranav Priya Rahul Ravi Riya Rohan "
         "Shreya Sneha Suresh Swati Tanvi Tarun Varun Vikram Yash Zoya Maya Elena Omar Grace Lucas Amara Chen Sofia "
         "Daniel Hana Joseph Mina Peter Ruth Samir Tara Victor Wendy Yusuf Clara Felix Ingrid Marco Nadia").split()

HINTS = {
    "name": ["Answer with just the name.", "Give only the name.", "Reply with the name only."],
    "integer": ["Answer with just the integer.", "Give only the whole number.", "Answer with a single integer."],
    "decimal": ["Answer with just the number, rounded to 2 decimal places if needed.",
                "Give only the number, to at most 2 decimal places."],
    "sequence": ["Answer with just the term, no spaces.", "Write only the result, without spaces."],
    "word": ["Answer with just the word.", "Reply with that single word."],
    "direction": ["Answer with just the direction (e.g. North, South-West)."],
}
WORDNUM = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
ORD = ["", "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]


def ordn(n):
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def join(xs, last="and"):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + f" {last} " + xs[-1]


def split_names(s):
    return re.split(r", | and ", s)


def num(x):
    """Exact number -> text with at most 2 decimals, or None if it does not fit."""
    x = Fraction(x)
    if (x * 100).denominator != 1:
        return None
    s = f"{float(x):.2f}".rstrip("0").rstrip(".")
    return s


def hint(rng, kind):
    # the kit's own wording most of the time, other wordings sometimes
    return HINTS[kind][0] if rng.random() < 0.6 else rng.choice(HINTS[kind])


def record(family, level, question, answer, answer_type, steps):
    question = question.strip()
    sol = "\n".join(s for s in steps if s) + f"\nANSWER: {answer}"
    h = hashlib.sha256(question.encode()).hexdigest()[:12]
    return {"id": f"{family}-{h}", "family": family, "difficulty": level, "answer_type": answer_type,
            "question": question, "answer": str(answer), "solution": sol}


def pick_which(flags):
    return {(1, 1): "both", (1, 0): "first", (0, 1): "second", (0, 0): "neither"}[tuple(int(f) for f in flags)]
