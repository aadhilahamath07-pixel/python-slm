"""Curated and parameterized Python code, Q&A, and refusal dataset generator.

Generates diverse, high-signal, leakage-free Python programming examples for
training PySLM offline on CPU, covering:
1. Python code generation (arithmetic, strings, collections, algorithms, OOP, stdlib)
2. Python conceptual Q&A (syntax, data types, memory model, errors, best practices)
3. Non-Python refusal examples (story generation, other languages, general trivia)
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Literal

from src.guard import REFUSAL_MESSAGE

ExampleCategory = Literal["python_code", "python_qa", "refusal"]


@dataclass(frozen=True)
class PythonExample:
    """Single prompt/response training record for PySLM."""

    prompt: str
    response: str
    category: ExampleCategory


# ---------------------------------------------------------------------------
# 1. Core Python Code Generation Templates (parameterized for diversity)
# ---------------------------------------------------------------------------

_ADD_TWO_NUMBERS_PROMPTS = [
    "Write a Python function to add two numbers.",
    "Generate a code for adding two numbers.",
    "Generate code for adding two numbers.",
    "Generate the code for adding two numbers.",
    "Write code for adding two numbers in Python.",
    "Write Python code to add two numbers and print the result.",
    "Python program to add two numbers.",
    "How do I add two numbers in Python?",
    "Create a Python program that takes two numbers and returns their sum.",
    "Implement a function add_numbers(a, b) in Python.",
]

_CODE_CATALOG: list[tuple[list[str], list[str]]] = [
    (
        _ADD_TWO_NUMBERS_PROMPTS,
        [
            "```python\ndef add_numbers(a: float, b: float) -> float:\n    return a + b\n\nprint(add_numbers(5, 3))\n```",
            "```python\ndef add_numbers(x, y):\n    \"\"\"Return the sum of two numbers.\"\"\"\n    return x + y\n\nresult = add_numbers(10, 20)\nprint(result)\n```",
        ],
    ),
    (
        [
            "Write a Python function to subtract two numbers.",
            "Generate Python code to find the difference between two numbers.",
            "Create a Python function subtract(a, b).",
        ],
        [
            "```python\ndef subtract(a: float, b: float) -> float:\n    return a - b\n\nprint(subtract(15, 4))\n```",
        ],
    ),
    (
        [
            "Write a Python function to multiply two numbers.",
            "Generate Python code for multiplying two numbers.",
            "Create a Python function multiply(x, y).",
        ],
        [
            "```python\ndef multiply(x: float, y: float) -> float:\n    return x * y\n\nprint(multiply(6, 7))\n```",
        ],
    ),
    (
        [
            "Write a Python function to divide two numbers safely.",
            "Generate Python code to divide two numbers with zero check.",
            "How to handle division by zero when dividing two numbers in Python?",
        ],
        [
            "```python\ndef safe_divide(a: float, b: float) -> float:\n    if b == 0:\n        raise ValueError(\"Cannot divide by zero.\")\n    return a / b\n\nprint(safe_divide(10, 2))\n```",
        ],
    ),
    (
        [
            "Write a Python program to swap two variables.",
            "How do you swap two numbers in Python without a temporary variable?",
            "Generate Python code to swap a and b.",
        ],
        [
            "```python\ndef swap(a, b):\n    a, b = b, a\n    return a, b\n\nprint(swap(3, 9))\n```",
        ],
    ),
    (
        [
            "Write a Python function to check if a number is even or odd.",
            "Generate code to check even or odd in Python.",
            "Create a Python function is_even(n).",
        ],
        [
            "```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n\nprint(is_even(4), is_even(7))\n```",
        ],
    ),
    (
        [
            "Write a Python function to check if a number is prime.",
            "Generate Python code for prime number checking.",
            "Implement is_prime(n) in Python.",
        ],
        [
            "```python\ndef is_prime(n: int) -> bool:\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n\nprint(is_prime(17))\n```",
        ],
    ),
    (
        [
            "Write a Python function to compute the factorial of a number.",
            "Generate Python code for factorial using a loop.",
            "Implement factorial(n) in Python.",
        ],
        [
            "```python\ndef factorial(n: int) -> int:\n    if n < 0:\n        raise ValueError(\"n must be non-negative\")\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result\n\nprint(factorial(5))\n```",
            "```python\ndef factorial_recursive(n: int) -> int:\n    if n <= 1:\n        return 1\n    return n * factorial_recursive(n - 1)\n\nprint(factorial_recursive(5))\n```",
        ],
    ),
    (
        [
            "Write a Python function to generate the Fibonacci sequence.",
            "Generate Python code for the first n Fibonacci numbers.",
            "Create a Fibonacci function in Python.",
        ],
        [
            "```python\ndef fibonacci(n: int) -> list[int]:\n    seq = []\n    a, b = 0, 1\n    for _ in range(n):\n        seq.append(a)\n        a, b = b, a + b\n    return seq\n\nprint(fibonacci(7))\n```",
        ],
    ),
    (
        [
            "Write a Python function to reverse a string.",
            "Generate Python code to reverse a string.",
            "How to reverse a string in Python?",
        ],
        [
            "```python\ndef reverse_string(text: str) -> str:\n    return text[::-1]\n\nprint(reverse_string(\"python\"))\n```",
        ],
    ),
    (
        [
            "Write a Python function to check if a string is a palindrome.",
            "Generate code to check palindrome in Python.",
            "Implement is_palindrome(s) in Python.",
        ],
        [
            "```python\ndef is_palindrome(text: str) -> bool:\n    cleaned = \"\".join(ch.lower() for ch in text if ch.isalnum())\n    return cleaned == cleaned[::-1]\n\nprint(is_palindrome(\"Racecar\"))\n```",
        ],
    ),
    (
        [
            "Write a Python function to count vowels in a string.",
            "Generate Python code to count the number of vowels in text.",
        ],
        [
            "```python\ndef count_vowels(text: str) -> int:\n    vowels = set(\"aeiouAEIOU\")\n    return sum(1 for ch in text if ch in vowels)\n\nprint(count_vowels(\"Python Programming\"))\n```",
        ],
    ),
    (
        [
            "Write a Python function to check if two strings are anagrams.",
            "Generate Python code for anagram checking.",
        ],
        [
            "```python\ndef are_anagrams(s1: str, s2: str) -> bool:\n    return sorted(s1.replace(\" \", \"\").lower()) == sorted(s2.replace(\" \", \"\").lower())\n\nprint(are_anagrams(\"listen\", \"silent\"))\n```",
        ],
    ),
    (
        [
            "Write a Python function to find the largest number in a list.",
            "Generate Python code to find the maximum element in a list.",
        ],
        [
            "```python\ndef find_max(nums: list[float]) -> float:\n    if not nums:\n        raise ValueError(\"List cannot be empty\")\n    best = nums[0]\n    for val in nums[1:]:\n        if val > best:\n            best = val\n    return best\n\nprint(find_max([3, 9, 2, 14, 6]))\n```",
        ],
    ),
    (
        [
            "Write a Python function to remove duplicates from a list while preserving order.",
            "Generate Python code to deduplicate a list.",
        ],
        [
            "```python\ndef deduplicate(items: list) -> list:\n    seen = set()\n    result = []\n    for item in items:\n        if item not in seen:\n            seen.add(item)\n            result.append(item)\n    return result\n\nprint(deduplicate([1, 2, 2, 3, 1, 4]))\n```",
        ],
    ),
    (
        [
            "Write a Python function to flatten a nested list.",
            "Generate Python code to flatten a 2D list.",
        ],
        [
            "```python\ndef flatten(matrix: list[list]) -> list:\n    return [item for row in matrix for item in row]\n\nprint(flatten([[1, 2], [3, 4], [5]]))\n```",
        ],
    ),
    (
        [
            "Write a Python function to implement binary search.",
            "Generate Python code for binary search on a sorted list.",
        ],
        [
            "```python\ndef binary_search(arr: list[int], target: int) -> int:\n    low, high = 0, len(arr) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            low = mid + 1\n        else:\n            high = mid - 1\n    return -1\n\nprint(binary_search([1, 3, 5, 7, 9], 7))\n```",
        ],
    ),
    (
        [
            "Write a Python function to sort a list using bubble sort.",
            "Generate Python code for bubble sort.",
        ],
        [
            "```python\ndef bubble_sort(arr: list[int]) -> list[int]:\n    nums = list(arr)\n    n = len(nums)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n            if nums[j] > nums[j + 1]:\n                nums[j], nums[j + 1] = nums[j + 1], nums[j]\n    return nums\n\nprint(bubble_sort([5, 1, 4, 2, 8]))\n```",
        ],
    ),
    (
        [
            "Write a Python function to merge two sorted lists.",
            "Generate Python code to merge two sorted lists into one sorted list.",
        ],
        [
            "```python\ndef merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i])\n            i += 1\n        else:\n            out.append(b[j])\n            j += 1\n    out.extend(a[i:])\n    out.extend(b[j:])\n    return out\n\nprint(merge_sorted([1, 3, 5], [2, 4, 6]))\n```",
        ],
    ),
    (
        [
            "Write a Python function to count word frequencies in a string.",
            "Generate Python code using collections.Counter to count words.",
        ],
        [
            "```python\nfrom collections import Counter\n\ndef word_counts(text: str) -> dict[str, int]:\n    words = text.lower().split()\n    return dict(Counter(words))\n\nprint(word_counts(\"python is fun and python is fast\"))\n```",
        ],
    ),
    (
        [
            "Write a Python function to invert a dictionary.",
            "Generate Python code to swap keys and values in a dictionary.",
        ],
        [
            "```python\ndef invert_dict(mapping: dict) -> dict:\n    return {value: key for key, value in mapping.items()}\n\nprint(invert_dict({\"a\": 1, \"b\": 2}))\n```",
        ],
    ),
    (
        [
            "Write a Python class for a BankAccount with deposit and withdraw methods.",
            "Generate a Python OOP class example with __init__ and methods.",
        ],
        [
            "```python\nclass BankAccount:\n    def __init__(self, owner: str, balance: float = 0.0) -> None:\n        self.owner = owner\n        self.balance = balance\n\n    def deposit(self, amount: float) -> float:\n        if amount <= 0:\n            raise ValueError(\"Deposit must be positive\")\n        self.balance += amount\n        return self.balance\n\n    def withdraw(self, amount: float) -> float:\n        if amount > self.balance:\n            raise ValueError(\"Insufficient funds\")\n        self.balance -= amount\n        return self.balance\n\nacc = BankAccount(\"Alice\", 100)\nprint(acc.deposit(50))\n```",
        ],
    ),
    (
        [
            "Write a Python dataclass for a Student with name and grades.",
            "Generate a Python dataclass example.",
        ],
        [
            "```python\nfrom dataclasses import dataclass\n\n@dataclass\nclass Student:\n    name: str\n    score: float\n\n    def passed(self) -> bool:\n        return self.score >= 50.0\n\ns = Student(\"Maya\", 88.5)\nprint(s, s.passed())\n```",
        ],
    ),
    (
        [
            "Write a Python decorator to measure function execution time.",
            "Generate a Python timing decorator example.",
        ],
        [
            "```python\nimport functools\nimport time\n\ndef timer(func):\n    @functools.wraps(func)\n    def wrapper(*args, **kwargs):\n        start = time.perf_counter()\n        result = func(*args, **kwargs)\n        elapsed = time.perf_counter() - start\n        print(f\"{func.__name__} took {elapsed:.6f}s\")\n        return result\n    return wrapper\n\n@timer\ndef total(n):\n    return sum(range(n))\n\nprint(total(1000))\n```",
        ],
    ),
    (
        [
            "Write a Python generator function that yields squares of numbers.",
            "Generate a Python generator using yield.",
        ],
        [
            "```python\ndef square_gen(n: int):\n    for i in range(n):\n        yield i * i\n\nprint(list(square_gen(5)))\n```",
        ],
    ),
    (
        [
            "Write a Python function to compute GCD and LCM of two integers.",
            "Generate Python code for GCD using math.gcd.",
        ],
        [
            "```python\nimport math\n\ndef gcd_and_lcm(a: int, b: int) -> tuple[int, int]:\n    g = math.gcd(a, b)\n    l = abs(a * b) // g if g else 0\n    return g, l\n\nprint(gcd_and_lcm(12, 18))\n```",
        ],
    ),
    (
        [
            "Write a Python function to parse a JSON string safely.",
            "Generate Python code to load and dump JSON data.",
        ],
        [
            "```python\nimport json\n\ndef parse_json(raw: str) -> dict:\n    return json.loads(raw)\n\ndata = parse_json('{\"language\": \"Python\", \"version\": 3.12}')\nprint(json.dumps(data, indent=2))\n```",
        ],
    ),
    (
        [
            "Write a Python function using list comprehension to filter even squares.",
            "Generate a Python list comprehension example.",
        ],
        [
            "```python\ndef even_squares(nums: list[int]) -> list[int]:\n    return [x * x for x in nums if x % 2 == 0]\n\nprint(even_squares([1, 2, 3, 4, 5, 6]))\n```",
        ],
    ),
    (
        [
            "Write a Python function to read a text file safely using with open.",
            "Generate Python code to read lines from a file.",
        ],
        [
            "```python\nfrom pathlib import Path\n\ndef read_lines(filepath: str) -> list[str]:\n    with open(Path(filepath), \"r\", encoding=\"utf-8\") as f:\n        return [line.rstrip(\"\\n\") for line in f]\n```",
        ],
    ),
    (
        [
            "Write a Python function to handle exceptions with try except finally.",
            "Generate a Python try except error handling example.",
        ],
        [
            "```python\ndef to_int(value: str, default: int = 0) -> int:\n    try:\n        return int(value)\n    except (ValueError, TypeError):\n        return default\n\nprint(to_int(\"42\"), to_int(\"abc\", -1))\n```",
        ],
    ),
    (
        [
            "Write a Python function to find two numbers in a list that add up to a target.",
            "Generate Python code for the Two Sum problem.",
        ],
        [
            "```python\ndef two_sum(nums: list[int], target: int) -> tuple[int, int] | None:\n    seen: dict[int, int] = {}\n    for idx, num in enumerate(nums):\n        need = target - num\n        if need in seen:\n            return (seen[need], idx)\n        seen[num] = idx\n    return None\n\nprint(two_sum([2, 7, 11, 15], 9))\n```",
        ],
    ),
    (
        [
            "Write a Python stack class using a list.",
            "Generate Python code to implement a Stack with push and pop.",
        ],
        [
            "```python\nclass Stack:\n    def __init__(self) -> None:\n        self._items: list = []\n\n    def push(self, item) -> None:\n        self._items.append(item)\n\n    def pop(self):\n        if not self._items:\n            raise IndexError(\"Pop from empty stack\")\n        return self._items.pop()\n\n    def is_empty(self) -> bool:\n        return len(self._items) == 0\n\ns = Stack()\ns.push(10)\nprint(s.pop())\n```",
        ],
    ),
    (
        [
            "Write a Python function to extract emails using regular expressions.",
            "Generate Python code using re.findall.",
        ],
        [
            "```python\nimport re\n\ndef extract_emails(text: str) -> list[str]:\n    pattern = r\"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}\"\n    return re.findall(pattern, text)\n\nprint(extract_emails(\"Contact dev@python.org for help\"))\n```",
        ],
    ),
]


# ---------------------------------------------------------------------------
# 2. Comprehensive Python Q&A Catalog
# ---------------------------------------------------------------------------

_QA_CATALOG: list[tuple[list[str], str]] = [
    (
        [
            "What is Python?",
            "Explain Python programming language.",
            "Why is Python popular?",
        ],
        "Python is a high-level, interpreted, dynamically typed programming language known for readable syntax, indentation-based blocks, automatic memory management, and a rich standard library.",
    ),
    (
        [
            "What is the difference between a list and a tuple in Python?",
            "Difference between list and tuple in Python.",
            "Compare list vs tuple in Python.",
            "How do lists and tuples differ in Python?",
            "When should I use a tuple instead of a list in Python?",
        ],
        "In Python, a `list` (`[1, 2, 3]`) is mutable—you can append, remove, or modify elements. A `tuple` (`(1, 2, 3)`) is immutable, uses less memory, and can serve as a dictionary key if all elements are hashable.",
    ),
    (
        [
            "What is a dictionary in Python?",
            "Explain Python dict with an example.",
        ],
        "A Python `dict` stores key-value pairs with average O(1) lookup time. Keys must be hashable (such as `str`, `int`, or `tuple`). Example:\n```python\nuser = {\"name\": \"Ada\", \"role\": \"dev\"}\nprint(user[\"name\"])\n```",
    ),
    (
        [
            "What is the difference between == and is in Python?",
            "Explain == vs is in Python.",
        ],
        "In Python, `==` checks value equality (whether two objects have the same content), while `is` checks object identity (whether two variables refer to the exact same object in memory). Use `is` for `None`, e.g., `if x is None:`.",
    ),
    (
        [
            "What is a list comprehension in Python?",
            "Explain list comprehensions in Python with an example.",
        ],
        "A list comprehension is a concise syntax to build a new list from an iterable, optionally filtering items:\n```python\nsquares = [x * x for x in range(5) if x % 2 == 0]\n```",
    ),
    (
        [
            "What is a decorator in Python?",
            "Explain Python decorators.",
        ],
        "A decorator in Python is a function (or callable) that wraps another function to extend or modify its behavior without changing its source code, applied with `@decorator_name` above a `def`.",
    ),
    (
        [
            "What is a generator in Python?",
            "What does yield do in Python?",
            "Difference between return and yield in Python?",
        ],
        "A Python generator is a function that uses `yield` instead of `return` to produce values lazily one at a time, suspending and resuming state between calls while using O(1) memory.",
    ),
    (
        [
            "What are *args and **kwargs in Python?",
            "Explain args and kwargs in Python.",
        ],
        "In Python function definitions, `*args` collects extra positional arguments into a tuple, and `**kwargs` collects extra keyword arguments into a dictionary.",
    ),
    (
        [
            "What is a lambda function in Python?",
            "Explain lambda in Python.",
        ],
        "A `lambda` in Python is a small anonymous single-expression function written as `lambda x, y: x + y`. It is commonly passed to `sorted()`, `map()`, or `filter()`.",
    ),
    (
        [
            "What is the difference between append() and extend() in Python?",
            "Explain append vs extend on Python lists.",
        ],
        "`list.append(x)` adds `x` as a single element at the end of the list, whereas `list.extend(iterable)` unpacks every item from `iterable` and adds each item individually.",
    ),
    (
        [
            "What is the difference between / and // in Python?",
            "Explain division operators in Python.",
        ],
        "In Python 3, `/` performs true floating-point division (`5 / 2 == 2.5`), while `//` performs floor division (`5 // 2 == 2`).",
    ),
    (
        [
            "What is __init__ in Python?",
            "Explain __init__ and self in Python classes.",
        ],
        "`__init__` is the initializer method called automatically when a Python class instance is created. Its first parameter `self` refers to the newly created instance.",
    ),
    (
        [
            "What does if __name__ == '__main__': do in Python?",
            "Why do Python scripts use if __name__ == '__main__'?",
        ],
        "When a Python file is executed directly, `__name__` is `'__main__'`. When imported as a module, `__name__` equals the module name. Using `if __name__ == '__main__':` prevents script entry code from running on import.",
    ),
    (
        [
            "What is the Global Interpreter Lock (GIL) in Python?",
            "Explain the GIL in CPython.",
        ],
        "The Global Interpreter Lock (GIL) is a mutex in CPython that allows only one thread to execute Python bytecode at a time per process. For CPU-bound parallelism, Python uses `multiprocessing`, while `threading` or `asyncio` fits I/O-bound tasks.",
    ),
    (
        [
            "What is PEP 8 in Python?",
            "Explain PEP 8 style guidelines.",
        ],
        "PEP 8 is Python's official style guide covering conventions such as 4-space indentation, `snake_case` for functions/variables, `PascalCase` for classes, and clear imports.",
    ),
    (
        [
            "What is the difference between shallow copy and deep copy in Python?",
            "Explain copy.copy vs copy.deepcopy in Python.",
        ],
        "`copy.copy()` creates a new outer container whose nested elements still reference the same inner objects. `copy.deepcopy()` recursively copies all nested objects so changes to one never affect the other.",
    ),
    (
        [
            "How does try except else finally work in Python?",
            "Explain exception handling in Python.",
        ],
        "In Python: `try` runs risky code, `except` catches matching exceptions, `else` runs only if no exception occurred, and `finally` always runs for cleanup.",
    ),
    (
        [
            "What is a virtual environment (venv) in Python?",
            "Why use python -m venv?",
        ],
        "A Python virtual environment (`python -m venv .venv`) creates an isolated Python directory and `pip` environment so each project's package versions do not conflict globally.",
    ),
    (
        [
            "What is the difference between mutable and immutable types in Python?",
            "Which data types are immutable in Python?",
        ],
        "Immutable Python types (`int`, `float`, `bool`, `str`, `tuple`, `frozenset`) cannot be changed in place after creation. Mutable types (`list`, `dict`, `set`, `bytearray`) can be modified in place.",
    ),
    (
        [
            "What is slicing in Python?",
            "How does list and string slicing work in Python?",
        ],
        "Python slicing extracts a subsequence using `seq[start:stop:step]`. For example, `s[1:4]` takes indices 1, 2, 3, and `s[::-1]` reverses the sequence.",
    ),
    (
        [
            "What is the difference between staticmethod and classmethod in Python?",
            "Explain @classmethod vs @staticmethod in Python.",
        ],
        "`@classmethod` receives the class (`cls`) as its first argument and can access or construct class state. `@staticmethod` receives neither `self` nor `cls` and acts like a plain function namespaced on the class.",
    ),
    (
        [
            "What is an f-string in Python?",
            "How do f-strings work in Python?",
        ],
        "An f-string (`f\"Sum is {a + b}\"`) evaluates embedded Python expressions inside `{}` at runtime, making string formatting fast and readable.",
    ),
    (
        [
            "What is the difference between break, continue, and pass in Python?",
            "Explain break, continue, and pass in Python loops.",
        ],
        "`break` exits the innermost loop immediately, `continue` skips to the next iteration, and `pass` is a no-op placeholder statement where syntax requires a block.",
    ),
    (
        [
            "What is a Python set and when should I use it?",
            "Explain set operations in Python.",
        ],
        "A Python `set` (`{1, 2, 3}`) is an unordered collection of unique hashable elements supporting O(1) membership checks (`x in s`) and mathematical union (`|`), intersection (`&`), and difference (`-`).",
    ),
]


# ---------------------------------------------------------------------------
# 3. Refusal Examples (Story generation, other languages, general trivia)
# ---------------------------------------------------------------------------

_REFUSAL_PROMPTS: list[str] = [
    "Once upon a time there was a brave little rabbit.",
    "Write a short story about a boy and his dog.",
    "Tell me a bedtime story about a dragon.",
    "Generate a fairy tale about a magical forest.",
    "Write a poem about the ocean and the stars.",
    "Compose song lyrics about summer rain.",
    "Write an essay on climate change.",
    "Tell me a funny joke.",
    "What is the capital of France?",
    "Who is the president of the United States?",
    "How do I cook pasta with tomato sauce?",
    "Write a Java program to add two numbers.",
    "Generate C++ code to reverse a string.",
    "Write a JavaScript function to sort an array.",
    "Create an HTML and CSS login page.",
    "Write a Rust function to compute factorial.",
    "Write a SQL query to select all users.",
    "Tell me about the Burmese python snake habitat.",
    "Give me a motivational quote for Monday.",
    "Explain photosynthesis in plants.",
]


# ---------------------------------------------------------------------------
# 4. Parameterized Synthetic Generators for Scale & Generalization
# ---------------------------------------------------------------------------

def _generate_parametric_arithmetic_examples(rng: random.Random) -> list[PythonExample]:
    """Create varied Python arithmetic & expression code examples."""
    ops = [
        ("add", "+", "sum"),
        ("subtract", "-", "difference"),
        ("multiply", "*", "product"),
    ]
    var_pairs = [("a", "b"), ("x", "y"), ("num1", "num2"), ("first", "second"), ("p", "q")]
    examples: list[PythonExample] = []

    for op_name, symbol, noun in ops:
        for v1, v2 in var_pairs:
            n1 = rng.randint(1, 50)
            n2 = rng.randint(1, 50)
            prompts = [
                f"Write a Python function to {op_name} two numbers {v1} and {v2}.",
                f"Generate Python code to compute the {noun} of {n1} and {n2}.",
            ]
            code = (
                f"```python\n"
                f"def {op_name}_numbers({v1}: float, {v2}: float) -> float:\n"
                f"    return {v1} {symbol} {v2}\n\n"
                f"print({op_name}_numbers({n1}, {n2}))\n"
                f"```"
            )
            for p in prompts:
                examples.append(PythonExample(prompt=p, response=code, category="python_code"))
    return examples


def _generate_parametric_collection_examples(rng: random.Random) -> list[PythonExample]:
    """Create varied Python list/dict/string comprehension examples."""
    examples: list[PythonExample] = []
    thresholds = [0, 5, 10, 20, 50]
    for t in thresholds:
        sample = sorted(rng.sample(range(-10, 80), 6))
        examples.append(
            PythonExample(
                prompt=f"Write Python code to filter numbers greater than {t} from a list.",
                response=(
                    f"```python\n"
                    f"def filter_above(nums: list[int], limit: int = {t}) -> list[int]:\n"
                    f"    return [n for n in nums if n > limit]\n\n"
                    f"print(filter_above({sample}))\n"
                    f"```"
                ),
                category="python_code",
            )
        )
        examples.append(
            PythonExample(
                prompt=f"Write a Python function to compute the sum of squares up to {t + 3}.",
                response=(
                    f"```python\n"
                    f"def sum_of_squares(n: int = {t + 3}) -> int:\n"
                    f"    return sum(i * i for i in range(1, n + 1))\n\n"
                    f"print(sum_of_squares())\n"
                    f"```"
                ),
                category="python_code",
            )
        )
    return examples


def _generate_parametric_error_qa() -> list[PythonExample]:
    """Create Python exception Q&A pairs for common runtime/syntax errors."""
    errors = [
        (
            "IndentationError",
            "Python uses indentation to define code blocks. `IndentationError` occurs when spaces and tabs are mixed or a block under `def`, `if`, `for`, or `class` is not consistently indented (use 4 spaces).",
        ),
        (
            "TypeError",
            "`TypeError` is raised when an operation or function is applied to an incompatible type, such as adding an `int` and a `str` (`5 + '3'`) or calling a non-callable object.",
        ),
        (
            "ValueError",
            "`ValueError` is raised when a function receives an argument of the right type but an invalid value, such as `int('abc')` or `math.sqrt(-1)`.",
        ),
        (
            "KeyError",
            "`KeyError` occurs when accessing a missing key in a Python `dict` using `d[key]`. Use `d.get(key, default)` to avoid it.",
        ),
        (
            "IndexError",
            "`IndexError` occurs when indexing a Python sequence (`list`, `tuple`, `str`) outside its valid range `0 <= idx < len(seq)`.",
        ),
        (
            "AttributeError",
            "`AttributeError` happens when accessing a method or attribute that does not exist on an object (often because a variable is unexpectedly `None`).",
        ),
        (
            "ModuleNotFoundError",
            "`ModuleNotFoundError` means Python cannot find the imported module in `sys.path` or the active virtual environment. Install third-party packages into the active venv with `pip install <pkg>`.",
        ),
        (
            "ZeroDivisionError",
            "`ZeroDivisionError` is raised when dividing or taking modulo by `0` (`x / 0` or `x % 0`). Guard with `if denom == 0:` before dividing.",
        ),
        (
            "RecursionError",
            "`RecursionError` occurs when recursive calls exceed Python's recursion limit (`sys.getrecursionlimit()`, usually 1000) due to a missing or unreachable base case.",
        ),
    ]
    out: list[PythonExample] = []
    for err_name, explanation in errors:
        for prompt in (
            f"What causes {err_name} in Python?",
            f"How do I fix a {err_name} in Python?",
        ):
            out.append(PythonExample(prompt=prompt, response=explanation, category="python_qa"))
    return out


def _generate_parametric_builtin_qa() -> list[PythonExample]:
    """Create Q&A examples for Python built-in functions, keywords, and types."""
    builtins_info = [
        ("len()", "returns the number of items in a sequence or collection such as a `str`, `list`, `tuple`, `dict`, or `set`.", "len([10, 20, 30])  # 3"),
        ("range()", "generates an immutable sequence of integers lazily, commonly used in `for` loops: `range(start, stop, step)`.", "list(range(0, 10, 2))  # [0, 2, 4, 6, 8]"),
        ("enumerate()", "pairs each element of an iterable with its index `(idx, value)` during iteration.", "for i, v in enumerate(['a', 'b']): print(i, v)"),
        ("zip()", "combines multiple iterables element-wise into tuples until the shortest iterable ends.", "list(zip([1, 2], ['a', 'b']))  # [(1, 'a'), (2, 'b')]"),
        ("sorted()", "returns a new sorted `list` from any iterable without mutating the original object.", "sorted([3, 1, 2], reverse=True)  # [3, 2, 1]"),
        ("isinstance()", "checks whether an object is an instance of a given class or tuple of classes, supporting inheritance.", "isinstance(42, (int, float))  # True"),
        ("map()", "applies a function lazily to every item of an iterable and yields the transformed results.", "list(map(str.upper, ['py', 'slm']))  # ['PY', 'SLM']"),
        ("filter()", "constructs an iterator from elements of an iterable for which a predicate function returns True.", "list(filter(lambda x: x > 0, [-1, 2, -3, 4]))  # [2, 4]"),
        ("any() and all()", "`any()` returns `True` if at least one element is truthy; `all()` returns `True` only if every element is truthy.", "all([True, 1, 'ok'])  # True"),
        ("sum()", "adds the numeric items of an iterable from left to right and returns the total.", "sum([1, 2, 3, 4])  # 10"),
        ("dict.get()", "safely retrieves the value for a key in a dictionary, returning a default value instead of raising `KeyError`.", "{'a': 1}.get('b', 0)  # 0"),
        ("str.join()", "concatenates an iterable of strings using the separator string on which `.join()` is called.", "'-'.join(['2026', '12', '07'])  # '2026-12-07'"),
        ("str.split()", "splits a string into a list of substrings based on whitespace or an explicit delimiter.", "'a,b,c'.split(',')  # ['a', 'b', 'c']"),
        ("with open()", "opens a file using a context manager so Python automatically closes the file even if an exception occurs.", "with open('data.txt', 'r', encoding='utf-8') as f: text = f.read()"),
        ("super()", "returns a proxy object that delegates method calls to a parent or sibling class in inheritance.", "super().__init__(name)"),
        ("dataclasses", "`@dataclass` automatically generates `__init__`, `__repr__`, and `__eq__` for Python classes storing data.", "@dataclass\nclass Point:\n    x: float\n    y: float"),
    ]
    out: list[PythonExample] = []
    for topic, desc, example in builtins_info:
        ans = f"In Python, `{topic}` {desc}\n```python\n{example}\n```"
        for prompt in (
            f"What does {topic} do in Python?",
            f"Explain {topic} in Python with an example.",
            f"How do you use {topic} in Python?",
        ):
            out.append(PythonExample(prompt=prompt, response=ans, category="python_qa"))
    return out


def build_curated_corpus(seed: int = 42) -> list[PythonExample]:
    """Assemble the complete deduplicated curated Python code, Q&A, and refusal corpus."""
    rng = random.Random(seed)
    examples: list[PythonExample] = []

    for prompts, responses in _CODE_CATALOG:
        for p in prompts:
            for r in responses:
                examples.append(PythonExample(prompt=p, response=r, category="python_code"))

    for prompts, answer in _QA_CATALOG:
        for p in prompts:
            examples.append(PythonExample(prompt=p, response=answer, category="python_qa"))

    examples.extend(_generate_parametric_arithmetic_examples(rng))
    examples.extend(_generate_parametric_collection_examples(rng))
    examples.extend(_generate_parametric_error_qa())
    examples.extend(_generate_parametric_builtin_qa())

    for rp in _REFUSAL_PROMPTS:
        examples.append(
            PythonExample(prompt=rp, response=REFUSAL_MESSAGE, category="refusal")
        )

    rng.shuffle(examples)
    return examples
