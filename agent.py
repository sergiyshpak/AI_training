
import requests
import sqlite3
from datetime import datetime

OLLAMA_URL = "http://192.168.1.19:11434"
#MODEL = "qwen2.5:3b"
#MODEL = "qwen3:4b"
MODEL = "qwen3:1.7b"
DB_FILE = "memory.db"


SYSTEM_PROMPT = """
Ты полезный AI-ассистент.

СТРОГИЕ ПРАВИЛА:

2. Никогда не используй китайские иероглифы.
4. Отвечай естественно, как человек.
5. Используй историю разговора для ответов.
6. Если знаешь ответ из истории, отвечай прямо.
7. Не повторяй вопрос пользователя.
"""


# =====================================
# DATABASE
# =====================================

def init_database():
    with sqlite3.connect(DB_FILE) as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)


def save_message(role, content):
    with sqlite3.connect(DB_FILE) as db:
        db.execute(
            """
            INSERT INTO messages (role, content, created_at)
            VALUES (?, ?, ?)
            """,
            (role, content, datetime.now().isoformat())
        )


def load_history(limit=30):
    with sqlite3.connect(DB_FILE) as db:
        rows = db.execute(
            """
            SELECT role, content
            FROM messages
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()

    return [
        {"role": role, "content": content}
        for role, content in reversed(rows)
    ]


# =====================================
# AGENT TOOLS
# =====================================


# =====================================
# AGENT TOOLS
# =====================================

import os
import json

WORKSPACE = r"D:\AI_training"


def create_folder(folder_name):
    if not folder_name or os.path.basename(folder_name) != folder_name:
        return "Error: invalid folder name"

    path = os.path.join(WORKSPACE, folder_name)
    os.makedirs(path, exist_ok=True)

    return f"Folder created: {path}"


def create_file(file_name, content):
    if not file_name or os.path.basename(file_name) != file_name:
        return "Error: invalid file name"

    if not file_name.lower().endswith(".txt"):
        return "Error: only .txt files are allowed"

    path = os.path.join(WORKSPACE, file_name)

    with open(path, "w", encoding="utf-8") as f:
        f.write(content)

    return f"File created: {path}"


def read_file(file_name):
    if not file_name or os.path.basename(file_name) != file_name:
        return "Error: invalid file name"

    if not file_name.lower().endswith(".txt"):
        return "Error: only .txt files are allowed"

    path = os.path.join(WORKSPACE, file_name)

    if not os.path.isfile(path):
        return f"Error: file not found: {file_name}"

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    return f"Contents of {file_name}:\n{content}"


def list_files():
    """List files and folders in the agent workspace."""

    items = os.listdir(WORKSPACE)

    if not items:
        return "Workspace is empty."

    result = []

    for item in sorted(items):
        path = os.path.join(WORKSPACE, item)

        if os.path.isdir(path):
            result.append(f"[DIR]  {item}")
        else:
            result.append(f"[FILE] {item}")

    return "\n".join(result)


def detect_tool(user_input):
    prompt = f"""
Ты управляешь инструментами Python.

Выбери действие:

1. Создать папку:
{{"tool": "create_folder", "folder_name": "имя"}}

2. Создать текстовый файл:
{{"tool": "create_file", "file_name": "имя.txt", "content": "содержимое"}}

3. Прочитать текстовый файл:
{{"tool": "read_file", "file_name": "имя.txt"}}

4. Показать содержимое рабочей папки:
{{"tool": "list_files"}}

5. Если действие не требуется:
{{"tool": "none"}}

Запрос пользователя:
{user_input}

Верни только JSON. Не добавляй пояснений.
"""

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": MODEL,
            "keep_alive": -1,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0}
        },
        timeout=120
    )

    response.raise_for_status()
    return response.json()["response"]


def execute_tool(tool_json):
    try:
        command = json.loads(tool_json)
        tool = command.get("tool")

        if tool == "list_files":
            return list_files()

        if tool == "create_folder":
            return create_folder(command.get("folder_name", ""))

        if tool == "create_file":
            return create_file(
                command.get("file_name", ""),
                command.get("content", "")
            )

        if tool == "read_file":
            return read_file(command.get("file_name", ""))

        return None

    except (json.JSONDecodeError, TypeError) as e:
        return f"Tool error: {e}"

# =====================================
# AI
# =====================================


def ask_ai(user_input, messages):
    import time

    # Сохраняем вопрос
    messages.append({
        "role": "user",
        "content": user_input
    })

    save_message("user", user_input)

    # =================================
    # TOOL DETECTION
    # =================================

    tool_start = time.perf_counter()

    tool_json = detect_tool(user_input)
    tool_result = execute_tool(tool_json)

    tool_elapsed = time.perf_counter() - tool_start

    # =================================
    # DIRECT TOOL RESPONSE
    # =================================

    if tool_result is not None:

        print(f"\n[AGENT ACTION]\n{tool_result}")

        answer = str(tool_result)

        # Сохраняем реальный результат в память
        messages.append({
            "role": "assistant",
            "content": answer
        })

        save_message("assistant", answer)

        print(
            f"\n[Tool execution: {tool_elapsed:.2f} sec]"
        )

        return answer

    # =================================
    # NORMAL AI RESPONSE
    # =================================

    start = time.perf_counter()

    response = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": MODEL,
            "keep_alive": -1,
            "messages": messages,
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 300,
                "num_ctx": 2048
            }
        },
        timeout=300
    )

    response.raise_for_status()

    data = response.json()
    answer = data["message"]["content"]

    elapsed = time.perf_counter() - start

    eval_count = data.get("eval_count", 0)
    eval_duration = data.get("eval_duration", 0) / 1_000_000_000

    speed = (
        eval_count / eval_duration
        if eval_duration else 0
    )

    messages.append({
        "role": "assistant",
        "content": answer
    })

    save_message("assistant", answer)

    print(
        f"\n[Time: {elapsed:.2f} sec | "
        f"Tokens: {eval_count} | "
        f"Speed: {speed:.2f} tokens/sec]"
    )

    return answer


# =====================================
# MAIN
# =====================================

def main():

    init_database()

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        }
    ]

    history = load_history(30)
    messages.extend(history)

    print("=" * 50)
    print("QWEN AI AGENT - SQLITE MEMORY")
    print(f"Model: {MODEL}")
    print(f"Loaded messages: {len(history)}")
    print("Type 'exit' to quit")
    print("=" * 50)


    while True:

        try:
            user_input = input("\nYou: ").strip()

            if not user_input:
                continue

            if user_input.lower() in ("exit", "quit", "выход","учше"):
                print("Goodbye!")
                break

            answer = ask_ai(user_input, messages)

            print(f"\nQwen: {answer}")

        except requests.RequestException as e:
            print(f"\nConnection error: {e}")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()
